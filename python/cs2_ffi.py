import ctypes
import os
import torch

LIB_PATH = os.environ.get("CS2_LIB", "./libcs2.so")
lib = ctypes.CDLL(LIB_PATH)

# const char* cs2_wm_last_error(void);
lib.cs2_wm_last_error.argtypes = []
lib.cs2_wm_last_error.restype  = ctypes.c_char_p

lib.cs2_wm_create_synthetic.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                        ctypes.c_int, ctypes.c_int, ctypes.c_uint32]
lib.cs2_wm_create_synthetic.restype  = ctypes.c_void_p
# int cs2_wm_api_version(void);
lib.cs2_wm_api_version.argtypes = []
lib.cs2_wm_api_version.restype  = ctypes.c_int

# void* cs2_wm_create(const char* cs2map_path, int num_envs, int width, int height,
#                     int shadows, int mode, uint32_t seed);
lib.cs2_wm_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                              ctypes.c_int, ctypes.c_int, ctypes.c_uint32]
lib.cs2_wm_create.restype  = ctypes.c_void_p

# void cs2_wm_destroy(void* handle);
lib.cs2_wm_destroy.argtypes = [ctypes.c_void_p]
lib.cs2_wm_destroy.restype  = None

# int cs2_wm_reset(void* handle, uint32_t seed, uint64_t stream_ptr);
lib.cs2_wm_reset.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64]
lib.cs2_wm_reset.restype  = ctypes.c_int



# int cs2_wm_load_config_yaml(void* handle, const char* yaml_path);
lib.cs2_wm_load_config_yaml.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
lib.cs2_wm_load_config_yaml.restype  = ctypes.c_int

# void cs2_wm_set_render_flags(void* handle, int draw_viewmodel, int draw_players, int shadows);
lib.cs2_wm_set_render_flags.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
lib.cs2_wm_set_render_flags.restype  = None

# int cs2_wm_load_visual_assets(void* handle, const char* vprof_path, const char* lut32_path,
#                               const char* skel_path, const char* optixir_path);
lib.cs2_wm_load_visual_assets.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p,
                                          ctypes.c_char_p, ctypes.c_char_p]
lib.cs2_wm_load_visual_assets.restype  = ctypes.c_int

# int cs2_wm_render_into(void* handle, void* d_rgb_u8, void* d_depth_u16, uint64_t stream_ptr);
lib.cs2_wm_render_into.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
lib.cs2_wm_render_into.restype  = ctypes.c_int

# int cs2_wm_get_obs_into(void* handle, void* d_legal_obs_f32, void* d_priv_obs_f32, uint64_t stream_ptr);
lib.cs2_wm_get_obs_into.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
lib.cs2_wm_get_obs_into.restype  = ctypes.c_int

# int cs2_wm_step_continuous_into(void* handle, const void* d_actions_f32_6, int ticks_per_step, int auto_reset,
#                                 void* d_rgb_u8, void* d_depth_u16, void* d_legal_obs_f32, void* d_priv_obs_f32,
#                                 void* d_rewards_f32, void* d_dones_u8, uint64_t stream_ptr);
lib.cs2_wm_step_continuous_into.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64,
]
lib.cs2_wm_step_continuous_into.restype = ctypes.c_int

# int cs2_wm_step_discrete_into(void* handle, const void* d_act_i32, int ticks_per_step, int auto_reset,
#                               void* d_rgb_u8, void* d_depth_u16, void* d_legal_obs_f32, void* d_priv_obs_f32,
#                               void* d_rewards_f32, void* d_dones_u8, uint64_t stream_ptr);
lib.cs2_wm_step_discrete_into.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64,
]
lib.cs2_wm_step_discrete_into.restype = ctypes.c_int

# void cs2_wm_get_map_info(void* handle, int* out_phys_tris, int* out_vis_tris, int* out_textures);
lib.cs2_wm_get_map_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int),
                                    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
lib.cs2_wm_get_map_info.restype  = None

# int cs2_wm_get_map_info_v2(void* handle, int* out_i32, char* out_name);
lib.cs2_wm_get_map_info_v2.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_char_p]
lib.cs2_wm_get_map_info_v2.restype  = ctypes.c_int

# int cs2_wm_num_envs(void* handle);
lib.cs2_wm_num_envs.argtypes = [ctypes.c_void_p]
lib.cs2_wm_num_envs.restype  = ctypes.c_int

# int cs2_wm_env_state_bytes(void);
lib.cs2_wm_env_state_bytes.argtypes = []
lib.cs2_wm_env_state_bytes.restype  = ctypes.c_int

# void* cs2_wm_env_states_ptr(void* handle);
lib.cs2_wm_env_states_ptr.argtypes = [ctypes.c_void_p]
lib.cs2_wm_env_states_ptr.restype  = ctypes.c_void_p

# int cs2_wm_num_discrete_actions(void);
lib.cs2_wm_num_discrete_actions.argtypes = []
lib.cs2_wm_num_discrete_actions.restype  = ctypes.c_int

# int cs2_wm_legal_obs_dim(void);
lib.cs2_wm_legal_obs_dim.argtypes = []
lib.cs2_wm_legal_obs_dim.restype  = ctypes.c_int

# int cs2_wm_priv_obs_dim(void);
lib.cs2_wm_priv_obs_dim.argtypes = []
lib.cs2_wm_priv_obs_dim.restype  = ctypes.c_int


class CS2Env:
    def __init__(self, num_envs, width=64, height=64, shadows=0, mode=4, seed=42):
        self.handle = lib.cs2_wm_create_synthetic(num_envs, width, height,
                                                  shadows, mode, seed)
        if not self.handle:
            msg = lib.cs2_wm_last_error()
            raise CS2Error("create_synthetic failed: " + (msg.decode() if msg else "empty msg"))
        self.num_envs = num_envs
        self.rew  = torch.zeros(num_envs, dtype=torch.float32, device="cuda")
        self.done = torch.zeros(num_envs, dtype=torch.uint8,   device="cuda")
        self.obs  = torch.zeros(num_envs, 32, dtype=torch.float32, device="cuda")

    def reset(self,seed):
        check(lib.cs2_wm_reset(self.handle,seed,0),"reset")

    def close(self):
        lib.cs2_wm_destroy(self.handle)


class CS2Error(RuntimeError):
    pass 


def check (code, what):
    "Raise an exception if a c call failed"
    if code != 0:
        msg = lib.cs2_wm_last_error()
        msg = msg.decode() if msg else "empty msg"
        raise CS2Error(f"{what}: code {code} - {msg}")
    return code
