#
# The original code is under the following copyright:
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE_GS.md file.
#
# For inquiries contact george.drettakis@inria.fr
#
# The modifications of the code are under the following copyright:
# Copyright (C) 2025, University of Liege
# TELIM research group, http://www.telecom.ulg.ac.be/
# All rights reserved.
# The modifications are under the LICENSE.md file.
#
# For inquiries contact jan.held@uliege.be
#

from argparse import ArgumentParser, Namespace
import sys
import os

class GroupParams:
    pass

class ParamGroup:
    def __init__(self, parser: ArgumentParser, name : str, fill_none = False):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            shorthand = False
            if key.startswith("_"):
                shorthand = True
                key = key[1:]
            t = type(value)
            value = value if not fill_none else None
            if shorthand:
                if t == bool:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, action="store_true")
                else:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, type=t)
            else:
                if t == bool:
                    group.add_argument("--" + key, default=value, action="store_true")
                else:
                    group.add_argument("--" + key, default=value, type=t)

    def extract(self, args):
        group = GroupParams()
        for arg in vars(args).items():
            if arg[0] in vars(self) or ("_" + arg[0]) in vars(self):
                setattr(group, arg[0], arg[1])
        return group

class ModelParams(ParamGroup): 
    def __init__(self, parser, sentinel=False):
        self.sh_degree = 3
        self.texture_sh_degree = 3
        self._source_path = ""
        self._model_path = ""
        self._images = "images"
        self._depths = ""
        self._resolution = -1
        self._white_background = False
        self.num_initial_points = -1
        self.use_original_scale_init = False
        self.data_device = "cuda"
        self.eval = False

        super().__init__(parser, "Loading Parameters", sentinel)


    def extract(self, args):
        g = super().extract(args)
        g.source_path = os.path.abspath(g.source_path)
        return g
    
class PreLoadParams(ParamGroup):
    def __init__(self, parser):
        self.segment = False
        self.ratio_threshold=0.75
        super.__init__(parser, "PreLoad Parameters")
        
class NeTxParams(ParamGroup):
    def __init__(self, parser, sentinel=False):
        self.log_hash_table_size = 21
        self.texture_limit = 1
        self.num_levels = 16
        self.minres = 16
        self.maxres = 512
        self.mlp_hidden_dim = 64
        self.mlp_output_dim = 48
        self.mlp_input_bias = 0.0
        self.num_layers = 2
        self.texture_query_mode = "dense"
        self.appearance_composition = "residual"
        super().__init__(parser, "Nexel Parameters", sentinel)

class PipelineParams(ParamGroup):
    def __init__(self, parser):
        self.convert_SHs_python = False
        self.compute_cov3D_python = False
        self.depth_ratio = 1.0
        self.debug = False
        self.render_scale = 0
        self.grid_threshold_factor = 1.0
        self.no_texture_clamp = False
        self.no_texture_antialiasing = False
        self.texture_candidate_mode = "max_alpha_transmittance"
        self.log_runtime_summary = False
        self.bool_settings = 0
        self.override_settings = -1        
        
        super().__init__(parser, "Pipeline Parameters")

class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        # Training iterations number
        self.iterations = 30_000
        
        # Opacity & weight
        self.set_weight = 0.28
        self.lr_weight = 0.03
        self.lambda_weight = 1.9e-06
        self.lr_opacity = 0.025
        
        # Trainable position settings
        self.position_lr_init = 0.00016
        self.position_lr_final = 0.0000016
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 30_000
        
        # Rendering loss settings        
        self.lambda_dssim = 0.2
        self.lambda_normal = 0.0
        self.lambda_grid = 0.01
        
        # Densification settings
        self.densification_interval = 500
        self.densify_from_iter = 500
        self.densify_until_iter = 10000

        self.random_background = False
        self.max_points = 4000000
        
        # Exposure settings
        self.exposure_lr_init = 0.01
        self.exposure_lr_final = 0.001
        self.exposure_lr_delay_steps = 0
        self.exposure_lr_delay_mult = 0.0
        self.percent_dense = 0.01
        
        # SH color and neural texture settings
        self.feature_lr = 0.0016        
        self.lr_grid_init = 0.001         
        self.lr_grid_final = 0.00001
        self.lr_grid_delay_mult = 1.0
        self.lr_grid_max_steps = 30_000
        
        self.lr_mlp_init = 0.001          
        self.lr_mlp_final = 0.00001
        self.lr_mlp_delay_mult = 1.0
        self.lr_mlp_max_steps = 30_000
        
        self.lambda_texture = 0.5
        self.texture_loss_target = "auto"
        self.image_loss_weight = 1.0
        self.texture_sh_unlock_steps = 1000
        
        # Learnable window function settings
        self.use_learnable_sigma = False
        self.set_sigma = 1.0       
        self.sigma_start = 0       
        self.sigma_until = 30_000   
        self.lr_sigma_delay_mult = 1.0

        self.lr_sigma_init = 0.001        
        self.lr_sigma_final = 0.00001     
        self.lr_sigma_max_steps = 30_000      
        
        # Loss of solid hard edges 
        self.lambda_sharpness = 0.01
        self.lambda_smoothness = 0.001
        self.start_sharpness_iter = 5000

        # Normal and depth loss
        self.lambda_depth = 0.05
        
        self.add_percentage = 1.23
        self.lambda_normals = 0.00005
        self.lambda_normals_super = 0.01
        self.iteration_mesh = 5000               
             
        
        # Add new triangles or vertices
        self.intervall_add_triangles = 500

        # Prune triangles and vertices
        self.prune_triangles_threshold = 0.235   
        
        
        # PARAMETER SECOND STAGE
        self.lr_triangles_points_init = 0.0015

        self.start_opacity_floor = 5000

        self.start_pruning = 4000
        self.final_opacity_iter = 24000


        self.splitt_large_triangles = 100
        self.start_upsampling = 20000
        self.upscaling_factor = 2

        self.size_probs_zero = 7.5e-05
        self.size_probs_zero_image_space = 0.0

        self.prune_size = 1400

        self.lambda_vertex = 0.00025
        self.max_diff_threshold = 0.5
        self.start_vertex_opt = 12000


        self.depth_lambda_init = 0.01
        self.depth_lambda_final = 0.001
        
        super().__init__(parser, "Optimization Parameters")

def update_indoor(params):
    params.add_percentage = 1.27
    params.densify_from_iter = 1000
    params.densify_until_iter = 10000
    params.feature_lr = 0.004
    params.size_probs_zero = 0.0
    params.splitt_large_triangles = 500
    params.start_pruning = 3000
    params.lr_weight = 0.05
    params.lambda_weight = 0.0
    params.lambda_normals = 0.00001
    params.lambda_normals_super = 0.01
    params.prune_size = 1300
    params.lambda_vertex = 0.00025
    params.depth_lambda_init = 0.0
    params.depth_lambda_final = 0.0
    params.iteration_mesh = 12000
    return params

def get_combined_args(parser : ArgumentParser):
    cmdlne_string = sys.argv[1:]
    cfgfile_string = "Namespace()"
    args_cmdline = parser.parse_args(cmdlne_string)

    # Saved cfg_args remains the source of truth for options omitted from the
    # current command line. Only explicit CLI options override the checkpoint.
    option_to_dest = {}
    for action in parser._actions:
        for option in action.option_strings:
            option_to_dest[option] = action.dest

    explicit_dests = set()
    for token in cmdlne_string:
        if not token.startswith("-"):
            continue
        option = token.split("=", 1)[0]
        dest = option_to_dest.get(option)
        if dest is not None:
            explicit_dests.add(dest)

    try:
        cfgfilepath = os.path.join(args_cmdline.model_path, "cfg_args")
        print("Looking for config file in", cfgfilepath)
        with open(cfgfilepath) as cfg_file:
            print("Config file found: {}".format(cfgfilepath))
            cfgfile_string = cfg_file.read()
    except TypeError:
        print("Config file not found at")
        pass
    args_cfgfile = eval(cfgfile_string)

    # Parser defaults fill attributes missing from old checkpoints, then saved
    # values and explicit CLI overrides are applied in that order.
    merged_dict = vars(args_cmdline).copy()
    merged_dict.update(vars(args_cfgfile))
    for k,v in vars(args_cmdline).items():
        if k in explicit_dests:
            merged_dict[k] = v
    return Namespace(**merged_dict)
