"""New diagnostic only: frozen full base, identical trainable neural fields."""
import os, sys, json, time, random, hashlib, tempfile
from pathlib import Path
from argparse import ArgumentParser, Namespace
import numpy as np
import torch
from torchvision.utils import save_image
from runtime import ROOT, verify_pc_runtime
from arguments import ModelParams, OptimizationParams, PipelineParams, NeTxParams
from scene import Scene, NTMeshModel
from formulation_control_pc import (controlled_render, fingerprint, freeze_base,
                                 vertex_rgb, selected_base, verify_pc_runtime)
from ntm_renderer import render
from utils.fixed_mesh_absolute_utils import (reset_neural_field,
    build_field_only_optimizer, update_field_learning_rates)
from utils.loss_utils import l1_loss, ssim
try:
    from fused_ssim import fused_ssim
except ImportError:
    fused_ssim = None

def write(path, obj):
    path = Path(path)
    path.write_text(json.dumps(obj,indent=2))
def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(8*1024*1024),b""): h.update(b)
    return h.hexdigest()
def field_hash(model):
    return {k:hashlib.sha256(getattr(model,k).detach().cpu().numpy().tobytes()).hexdigest()
            for k in ("grid","weights","biases")}

def main():
    ap=ArgumentParser()
    mp=ModelParams(ap); op=OptimizationParams(ap)
    pp=PipelineParams(ap); nt=NeTxParams(ap)
    ap.add_argument("--source_model_path",required=True)
    ap.add_argument("--control_parent",required=True)
    ap.add_argument("--seed",type=int,default=20261026)
    ap.add_argument("--validation_only",action="store_true")
    a=ap.parse_args()
    ds=mp.extract(a); opt=op.extract(a); pipe=pp.extract(a); net=nt.extract(a)
    if net.texture_query_mode!="dense" or net.texture_limit!=1:
        raise ValueError("Control is dense K=1 only")
    runtime=verify_pc_runtime()
    code_hashes={p.name:sha(p) for p in Path(__file__).parent.glob("*.py")}
    torch.set_num_threads(4)
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    source=Path(a.source_model_path).resolve()
    checkpoint=source/"point_cloud/iteration_30000/point_cloud_state_dict.pt"
    source_hash=sha(checkpoint)
    parent=Path(a.control_parent); parent.mkdir(parents=True,exist_ok=True)
    output=parent/source.name; output.mkdir()
    ds.model_path=str(source)
    model=NTMeshModel(ds.sh_degree,ds.texture_sh_degree,net)
    model.scaling=1
    scene=Scene(ds,model,opt.set_weight,opt.set_sigma,load_iteration=30000,shuffle=False)
    freeze_base(model)
    original=fingerprint(model)
    manifest={"status":"initialized","source":str(source),"source_checkpoint_sha256":source_hash,
        "output":str(output),"seed":a.seed,"iterations":a.iterations,
        "train_scale":1,"eval_scale":2,"query_mode":"dense","K":1,"gate":.1,
        "candidate":"max_alpha_transmittance","frozen":original,
        "objective":"0.8 L1 + 0.2 D-SSIM + existing grid regularizer; no auxiliary residual loss",
        "runtime_address":"perspective-correct address; source rebuild",
        "scope":"matched frozen-base diagnostic, not full Nexels reproduction",
        "cli":vars(a),"variants":{},"runtime_verified":runtime,"code_sha256":code_hashes,
        "base_subtraction":"inverse-PC normalized to inherited affine RGB, protocol pc-v3"}
    write(output/"manifest.json",manifest)
    print("CONTROL_OUTPUT",output,flush=True)
    bg=torch.tensor([1.,1.,1.] if ds.white_background else [0.,0.,0.],device="cuda")
    init_hash=None
    for mode in ("residual","replacement"):
        variant=output/mode; variant.mkdir()
        scene.model_path=str(variant)
        ds.model_path=str(variant)
        (variant/"cfg_args").write_text(str(Namespace(**vars(ds))))
        model.scaling=1
        reset_neural_field(model)
        model.texture_limit=1; model.texture_query_mode=0
        h=field_hash(model)
        if init_hash is None: init_hash=h
        assert h==init_hash, "Unequal initial field"
        optimizer,gs,ms=build_field_only_optimizer(model,opt)
        scales=model.hash_grid_settings.scale_min*torch.pow(
            model.hash_grid_settings.scale_factor,
            torch.arange(model.hash_grid_settings.num_levels,device="cuda",dtype=torch.float32))
        schedule=random.Random(a.seed)
        cameras=[]; camera_order=hashlib.sha256()
        t0=time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        item={"initial_field":h,"trainable_field_params":sum(
              getattr(model,k).numel() for k in ("grid","weights","biases")),
              "active_frozen_base_params":model._features_dc.numel()+model._features_rest.numel(),
              "fallback_query_evaluations":0,"max_fallback_in_view":0}
        manifest["variants"][mode]=item; manifest["status"]="training_"+mode
        write(output/"manifest.json",manifest)
        for i in range(1,a.iterations+1):
            if not cameras: cameras=scene.getTrainCameras().copy()
            camera=cameras.pop(schedule.randrange(len(cameras)))
            camera_order.update(camera.image_name.encode()+b"\0")
            update_field_learning_rates(optimizer,i,gs,ms)
            if opt.texture_sh_unlock_steps>0 and i%opt.texture_sh_unlock_steps==0:
                model.oneupTextureSHdegree()
            optimizer.zero_grad(set_to_none=True)
            image,checks=controlled_render(camera,model,pipe,bg,mode)
            item["fallback_query_evaluations"]+=checks["native_fallback_count"]
            item["max_fallback_in_view"]=max(item["max_fallback_in_view"],checks["native_fallback_count"])
            gt=camera.original_image.cuda()
            l1=l1_loss(image,gt)
            score=(fused_ssim(image[None],gt[None]) if fused_ssim else ssim(image,gt))
            grid_loss=opt.lambda_grid*torch.sum(model.grid**2/scales[:,None,None]**3)
            loss=(1-opt.lambda_dssim)*l1+opt.lambda_dssim*(1-score)+grid_loss
            if not torch.isfinite(loss): raise FloatingPointError((mode,i,float(loss)))
            loss.backward()
            assert all(getattr(model,k).grad is None for k in original)
            optimizer.step()
            if i==1 or i%100==0:
                print("CONTROL_PROGRESS",mode,i,float(loss),time.perf_counter()-t0,flush=True)
        torch.cuda.synchronize()
        item.update(train_seconds=time.perf_counter()-t0,
              train_peak_allocated=torch.cuda.max_memory_allocated(),
              train_peak_reserved=torch.cuda.max_memory_reserved(),
              camera_order_sha256=camera_order.hexdigest())
        assert fingerprint(model)==original,"Frozen base changed"
        item["frozen_after"]=fingerprint(model)
        if mode=="replacement":
            assert item["camera_order_sha256"]==manifest["variants"]["residual"]["camera_order_sha256"]
        if not a.validation_only: scene.save(a.iterations)
        # Same saved PNG and metric pipeline as original rendering.
        model.scaling=2
        method=variant/"test"/("ours_"+str(a.iterations))
        for name in ("renders","gt"): (method/name).mkdir(parents=True)
        with torch.no_grad():
            for j,camera in enumerate(scene.getTestCameras()):
                image,_=controlled_render(camera,model,pipe,bg,mode)
                save_image(image.clamp(0,1),method/"renders"/f"{j:05d}.png")
                save_image(camera.original_image,method/"gt"/f"{j:05d}.png")
        del optimizer
        torch.cuda.empty_cache()
        manifest["status"]="rendered_"+mode
        write(output/"manifest.json",manifest)
    assert sha(checkpoint)==source_hash
    manifest["source_unchanged"]=True
    manifest["status"]="rendered_both_validation" if a.validation_only else "rendered_both"
    write(output/"manifest.json",manifest)
    print("CONTROL_RENDERED",str(output),flush=True)

if __name__=="__main__":
    main()
