"""Interpolate two held-out cameras; screen-aligned differences include motion."""
import os,sys,json,ast,hashlib,time,subprocess
from pathlib import Path
from argparse import ArgumentParser
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation,Slerp
from torchvision.utils import save_image
from PIL import Image,ImageDraw
from runtime import verify_pc_runtime
RUNTIME = verify_pc_runtime()
from arguments import ModelParams,PipelineParams,NeTxParams
from scene import NTMeshModel
from scene.dataset_readers import readColmapSceneInfo
from scene.cameras import MiniCam
from utils.camera_utils import cameraList_from_camInfos
from utils.graphics_utils import getProjectionMatrix
from ntm_renderer import render

def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    ap=ArgumentParser()
    ap.add_argument("--model",required=True);ap.add_argument("--output",required=True)
    ap.add_argument("--source-path", required=True)
    ap.add_argument("--span",type=float,default=1.0)
    ap.add_argument("--expected-source-sha256")
    ap.add_argument("--frames",type=int,default=19)
    a=ap.parse_args()
    started=time.time()
    if a.frames < 2 or not 0 < a.span <= 1:
        raise ValueError("Invalid path")
    out=Path(a.output)
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    p=ArgumentParser();mp=ModelParams(p);pp=PipelineParams(p);nt=NeTxParams(p)
    args=p.parse_args([])
    source=Path(a.model)
    call=ast.parse((source/"cfg_args").read_text().strip(),mode="eval").body
    for kw in call.keywords:setattr(args,kw.arg,ast.literal_eval(kw.value))
    args.source_path=a.source_path
    args.data_device="cpu";args.eval=True
    args.texture_query_mode="dense";args.texture_limit=1
    args.texture_candidate_mode="max_alpha_transmittance"
    args.render_scale=2
    ds=mp.extract(args);pipe=pp.extract(args)
    torch.set_num_threads(4)
    model=NTMeshModel(3,3,nt.extract(args))
    ck=source/"point_cloud/iteration_30000/point_cloud_state_dict.pt"
    before=sha(ck)
    if a.expected_source_sha256 and before != a.expected_source_sha256:
        raise RuntimeError("Source checkpoint does not match the requested SHA-256")
    cfg_before=sha(source/"cfg_args")
    model.load_parameters(str(ck.parent));model.scaling=2
    model.texture_query_mode=0;model.texture_limit=1
    if not getattr(model,"neural_texture_enabled",True):
        raise RuntimeError("Field disabled in source")
    model.active_sh_degree=3;model.active_texture_sh_degree=3
    torch.cuda.reset_peak_memory_stats()
    info=readColmapSceneInfo(ds.source_path,ds.images,True)
    cams=cameraList_from_camInfos(info.test_cameras[:2],1.,ds)
    assert len(cams)==2
    c0,c1=cams
    assert (c0.image_width,c0.image_height)==(c1.image_width,c1.image_height)
    poses=[torch.linalg.inv(c.world_view_transform.T).cpu().numpy() for c in cams]
    rotations=Slerp([0.,1.],Rotation.from_matrix(np.stack([x[:3,:3] for x in poses])))
    bg=torch.tensor([1.,1.,1.] if ds.white_background else [0.,0.,0.],device="cuda")
    for name in ["base","combined","residual_vis"]:(out/name).mkdir()
    rows=[];previous=None
    with torch.no_grad():
        for i,t in enumerate(np.linspace(0,a.span,a.frames)):
            pose=np.eye(4);pose[:3,:3]=rotations([t]).as_matrix()[0]
            pose[:3,3]=(1-t)*poses[0][:3,3]+t*poses[1][:3,3]
            view=torch.tensor(np.linalg.inv(pose),dtype=torch.float32,device="cuda").T.contiguous()
            fx=(1-t)*c0.FoVx+t*c1.FoVx;fy=(1-t)*c0.FoVy+t*c1.FoVy
            proj=getProjectionMatrix(.01,100.,fx,fy).T.to("cuda")
            camera=MiniCam(c0.image_width,c0.image_height,fy,fx,.01,100.,view,(view[None]@proj[None])[0])
            pkg=render(camera,model,pipe,bg,render_aux=False)
            combined=pkg["render"].clamp(0,1)
            base=F.interpolate(pkg["out_no_texture"][None],size=(camera.image_height,camera.image_width),mode="area")[0].clamp(0,1)
            residual=F.interpolate(pkg["out_texture"][None],size=(camera.image_height,camera.image_width),mode="area")[0]
            for name,image in [("base",base),("combined",combined),("residual_vis",(.5+2*residual).clamp(0,1))]:
                save_image(image,out/name/f"{i:03d}.png")
            ids=pkg["texture_ids"].reshape(2*camera.image_height,2*camera.image_width)[1::2,1::2]
            weights=pkg["texture_weights"].reshape(2*camera.image_height,2*camera.image_width)[1::2,1::2]
            valid=(ids>=0)&(weights>.1)
            row={"frame":i,"t":float(t),"image_shape":list(combined.shape)}
            if list(combined.shape)!=[3,camera.image_height,camera.image_width]:
                raise RuntimeError("Unexpected resolved shape")
            if not all(torch.isfinite(x).all().item() for x in (combined,base,residual)):
                raise FloatingPointError("Non-finite path output")
            raw_base=F.interpolate(pkg["out_no_texture"][None],size=(camera.image_height,camera.image_width),mode="area")[0]
            row["composition_max_abs_error"]=float(((raw_base+residual).clamp(0,1)-combined).abs().max())
            if row["composition_max_abs_error"]>2e-5:
                raise RuntimeError("Base plus field does not reproduce composed RGB")
            if previous is not None:
                pi,pv,pb,pc,pr=previous
                both=valid&pv
                delta=(residual-pr).abs().mean(dim=0)
                cell=int(F.adaptive_avg_pool2d(delta[None,None],(8,8)).reshape(-1).argmax())
                cy,cx=divmod(cell,8)
                iw,ih=camera.image_width,camera.image_height
                row["residual_change_crop_box"]=[int(max(0,cx-1)*iw/8),int(max(0,cy-1)*ih/8),int(min(8,cx+2)*iw/8),int(min(8,cy+2)*ih/8)]
                row.update(screen_aligned_carrier_switch_fraction=float(((ids!=pi)&both).sum()/both.sum().clamp_min(1)),
                    base_screen_L1=float((base-pb).abs().mean()),
                    combined_screen_L1=float((combined-pc).abs().mean()),
                    residual_screen_L1=float((residual-pr).abs().mean()))
            rows.append(row)
            previous=(ids.clone(),valid.clone(),base.clone(),combined.clone(),residual.clone())
            print("PATH_FRAME",source.name,i,flush=True)
    assert sha(ck)==before
    assert sha(source/"cfg_args")==cfg_before
    report={"scene":source.name,"checkpoint_sha256":before,"source_unchanged":True,
        "endpoints":[c.image_name for c in cams],"frames":a.frames,"scale":2,"path_fraction":a.span,
        "rotation_span_degrees":float(Rotation.from_matrix(poses[0][:3,:3].T@poses[1][:3,:3]).magnitude()*180/np.pi*a.span),
        "translation_span_scene_units":float(np.linalg.norm(poses[1][:3,3]-poses[0][:3,3])*a.span),
        "interpolation":"camera-to-world translation lerp, rotation SLERP, FOV lerp",
        "scope":"Limited qualitative inspection only. Screen-aligned changes include real motion/occlusion; not a flicker score or temporal-continuity proof.",
        "runtime_address":"perspective-correct export (source rebuild)",
        "runtime_verified":verify_pc_runtime(),"device":torch.cuda.get_device_name(),
        "source_model":str(source),"cfg_sha256":cfg_before,
        "query_mode":"dense","K":1,"gate":.1,"candidate":"max_alpha_transmittance",
        "base_sh_degree":3,"field_sh_degree":3,"started_unix":started,"finished_unix":time.time(),
        "peak_allocated_bytes":torch.cuda.max_memory_allocated(),"peak_reserved_bytes":torch.cuda.max_memory_reserved(),
        "visual_inspection_status":"pending; generated frames are not yet a no-popping observation",
        "code_sha256":{p.name:sha(p) for p in Path(__file__).parent.glob("*.py")},
        "rows":rows}
    report["image_sha256"]={name:{p.name:sha(p) for p in sorted((out/name).glob("*.png"))} for name in ("base","combined","residual_vis")}
    (out/"path_report.json").write_text(json.dumps(report,indent=2))
    indices=[round(i*(a.frames-1)/4) for i in range(5)]
    for crop in [False,True]:
        width=360;height=240
        canvas=Image.new("RGB",(width*5,(height+24)*2),"white");draw=ImageDraw.Draw(canvas)
        for r,name in enumerate(["base","combined"]):
            for j,index in enumerate(indices):
                im=Image.open(out/name/f"{index:03d}.png").convert("RGB")
                if crop:
                    w,h=im.size;im=im.crop((int(w*.3),int(h*.3),int(w*.7),int(h*.7)))
                im.thumbnail((width,height))
                canvas.paste(im,(j*width,r*(height+24)+24))
                draw.text((j*width+3,r*(height+24)+3),f"{name} frame {index}",fill="black")
        canvas.save(out/("contact_crop.png" if crop else "contact_full.png"))
    print("PATH_COMPLETE",str(out),flush=True)
if __name__=="__main__":main()
