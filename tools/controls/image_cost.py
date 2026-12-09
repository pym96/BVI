"""Matched image-only runtime benchmark; new independent outputs only."""
import os,sys,ast,json,time,math,hashlib,threading,ctypes
from pathlib import Path
from argparse import ArgumentParser
import torch
import torch.nn.functional as F

class ProcessMemory:
    class Info(ctypes.Structure):
        _fields_=[("pid",ctypes.c_uint),("usedGpuMemory",ctypes.c_ulonglong),
                  ("gpuInstanceId",ctypes.c_uint),("computeInstanceId",ctypes.c_uint)]
    def __init__(self,uuid):
        self.lib=ctypes.CDLL("libnvidia-ml.so.1")
        assert self.lib.nvmlInit_v2()==0
        self.handle=ctypes.c_void_p()
        assert self.lib.nvmlDeviceGetHandleByUUID(uuid.encode(),ctypes.byref(self.handle))==0
        self.stop=threading.Event(); self.samples=[]; self.others=set(); self.errors=[]
    def sample(self):
        n=ctypes.c_uint(128); arr=(self.Info*128)()
        rc=self.lib.nvmlDeviceGetComputeRunningProcesses_v2(self.handle,ctypes.byref(n),arr)
        if rc: self.errors.append(rc); return
        for info in arr[:n.value]:
            if info.pid==os.getpid():
                self.samples.append((time.monotonic(),int(info.usedGpuMemory)))
            else: self.others.add(info.pid)
    def start(self):
        self.sample()
        def loop():
            while not self.stop.wait(.005): self.sample()
        self.thread=threading.Thread(target=loop,daemon=True); self.thread.start()
    def finish(self):
        self.sample(); self.stop.set(); self.thread.join()
        if self.errors or not self.samples: raise RuntimeError(("NVML",self.errors))
        gaps=[self.samples[i][0]-self.samples[i-1][0] for i in range(1,len(self.samples))]
        return {"sampled_process_peak_bytes":max(x[1] for x in self.samples),
                "nvml_samples":len(self.samples),"target_sampling_interval_seconds":.005,
                "observed_mean_interval_seconds":sum(gaps)/len(gaps) if gaps else None,
                "observed_max_interval_seconds":max(gaps) if gaps else None,
                "other_compute_pids":sorted(self.others)}

def digest(t):
    return hashlib.sha256(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    ap=ArgumentParser()
    ap.add_argument("--backend",choices=["ms","bvi"],required=True)
    ap.add_argument("--model",required=True); ap.add_argument("--output",required=True)
    ap.add_argument("--source-path", required=True)
    ap.add_argument("--ms-repo", type=Path)
    a=ap.parse_args()
    if a.backend=="ms" and not a.ms_repo: ap.error("MS requires --ms-repo")
    if not os.environ.get("CUDA_VISIBLE_DEVICES","").startswith("GPU-"): ap.error("Select one GPU by UUID for NVML sampling")
    repo=a.ms_repo.resolve() if a.backend=="ms" else Path(__file__).resolve().parents[2]
    sys.path.insert(0,str(repo))
    from arguments import ModelParams,PipelineParams
    from scene.dataset_readers import readColmapSceneInfo
    from utils.camera_utils import cameraList_from_camInfos
    params=ArgumentParser();mp=ModelParams(params);pp=PipelineParams(params)
    if a.backend=="bvi":
        from runtime import require_variant
        require_variant("affine")
        from arguments import NeTxParams
        nt=NeTxParams(params)
    args=params.parse_args([])
    source=Path(a.model).resolve()
    call=ast.parse((source/"cfg_args").read_text().strip(),mode="eval").body
    for kw in call.keywords: setattr(args,kw.arg,ast.literal_eval(kw.value))
    args.source_path=a.source_path
    args.data_device="cpu";args.eval=True;args.render_scale=2
    ds=mp.extract(args);pipe=pp.extract(args)
    torch.set_num_threads(4)
    if a.backend=="bvi":
        from scene import NTMeshModel
        from ntm_renderer import render
        model=NTMeshModel(ds.sh_degree,ds.texture_sh_degree,nt.extract(args))
        def image(cam):
            return render(cam,model,pipe,bg,render_aux=False)["render"]
        import diff_ntm_rasterization as ext
    else:
        from scene.triangle_model import TriangleModel
        from triangle_renderer import render as official_render
        from diff_triangle_rasterization import TriangleRasterizationSettings,TriangleRasterizer
        import diff_triangle_rasterization as ext
        model=TriangleModel(ds.sh_degree)
        def image(cam):
            h,w=cam.image_height,cam.image_width
            settings=TriangleRasterizationSettings(image_height=2*h,image_width=2*w,
                tanfovx=math.tan(cam.FoVx*.5),tanfovy=math.tan(cam.FoVy*.5),
                bg=bg,scale_modifier=1.,viewmatrix=cam.world_view_transform,
                projmatrix=cam.full_proj_transform,sh_degree=model.active_sh_degree,
                campos=cam.camera_center,prefiltered=False,debug=pipe.debug)
            raster=TriangleRasterizer(raster_settings=settings)
            out=raster(vertices=model.get_vertices,
                triangles_indices=model.get_triangle_indices,
                vertex_weights=model.get_vertex_weight.squeeze(),sigma=model.get_sigma,
                shs=model.get_features,colors_precomp=None,
                scaling=torch.zeros_like(model._triangle_indices[:,0],dtype=torch.float32,device="cuda"))[0]
            return F.interpolate(out[None],size=(h,w),mode="area")[0]
    ck=source/"point_cloud/iteration_30000/point_cloud_state_dict.pt"
    before=sha(ck)
    model.load_parameters(str(ck.parent));model.scaling=2
    bg=torch.tensor([1.,1.,1.] if ds.white_background else [0.,0.,0.],device="cuda")
    info=readColmapSceneInfo(ds.source_path,ds.images,True)
    cameras=cameraList_from_camInfos(info.test_cameras,1.,ds)
    camera_records=[{"name":c.image_name,"shape":list(c.original_image.shape),
        "gt_sha256":digest(c.original_image),"view_sha256":digest(c.world_view_transform),
        "proj_sha256":digest(c.full_proj_transform)} for c in cameras]
    outpath=Path(a.output)
    if outpath.exists(): raise FileExistsError(outpath)
    with torch.no_grad():
        comparison_error=0.
        if a.backend=="ms":
            expected=official_render(cameras[0],model,pipe,bg)["render"]
            actual=image(cameras[0])
            comparison_error=float((expected-actual).abs().max())
            assert comparison_error<1e-6,comparison_error
            del actual,expected
        for i in range(3):
            warm=image(cameras[i%len(cameras)])
            del warm
        torch.cuda.synchronize()
        elapsed=[]
        for repeat in range(2):
            for cam in cameras:
                torch.cuda.synchronize();t0=time.perf_counter()
                rendered=image(cam)
                torch.cuda.synchronize();elapsed.append((time.perf_counter()-t0)*1000)
                del rendered
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        monitor=ProcessMemory(os.environ["CUDA_VISIBLE_DEVICES"])
        monitor.start()
        for cam in cameras:
            rendered=image(cam)
            torch.cuda.synchronize()
            del rendered
        memory=monitor.finish()
        memory.update(torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      torch_peak_reserved_bytes=torch.cuda.max_memory_reserved())
    assert sha(ck)==before
    binary=next(Path(ext.__file__).parent.glob("_C*.so"))
    result={"backend":a.backend,"model":str(source),"checkpoint_sha256":before,
        "source_unchanged":True,"device_uuid":os.environ["CUDA_VISIBLE_DEVICES"],
        "torch":torch.__version__,"cuda":torch.version.cuda,"binary":str(binary),
        "binary_sha256":sha(binary),"camera_records":camera_records,
        "scale":2,"train_protocol_folder":source.parent.name,
        "timing_scope":"image-only frontend plus area resolve; excludes PNG/GT I/O; synchronized wall time",
        "memory_scope":"inference process; CPU-resident GT; NVML sampled total vs PyTorch allocator peak",
        "wrapper_rgb_max_error":comparison_error,"render_ms":elapsed,
        "mean_ms":sum(elapsed)/len(elapsed),"fps":1000/(sum(elapsed)/len(elapsed)),
        "memory":memory}
    outpath.parent.mkdir(parents=True,exist_ok=True)
    outpath.write_text(json.dumps(result,indent=2))
    print("MATCHED_COST_RESULT",str(outpath),result["fps"],memory,flush=True)
if __name__=="__main__":main()
