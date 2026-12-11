#pragma once
/* Lightweight zero-dependency YAML loader for cs2.c config.yaml.
 * Maps sim:, render:, and assets: sections directly onto CS2RenderConfig + runtime settings. */
#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "renderer/raytracer.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    /* sim */
    char     map_path[512];
    int      num_envs;
    int      mode;
    int      ticks_per_frame;
    int      auto_reset;
    uint32_t seed;
    /* render */
    int             backend; /* 0=native, 1=cuda_fast, 2=optix */
    CS2RenderConfig render;
    /* assets */
    char vprof_dir[512];
    char skel_bin[512];
    char optix_ir[512];
} CS2AppConfig;

static inline const char* cs2_data_dir(void) {
    const char* env = getenv("CS2_DATA_DIR") ? getenv("CS2_DATA_DIR") : getenv("CS2SIM_DATA_DIR");
    return (env && *env) ? env : "data";
}

static inline void cs2_config_defaults(CS2AppConfig* c) {
    memset(c, 0, sizeof(*c));
    const char* dd = cs2_data_dir();
    snprintf(c->map_path, sizeof(c->map_path), "%s/cache/de_dust2.cs2map", dd);
    c->num_envs = 4096;
    c->mode = 4;
    c->ticks_per_frame = 2;
    c->auto_reset = 1;
    c->seed = 42;
    c->backend = 2; /* optix */

    c->render.width = 64;
    c->render.height = 64;
    c->render.fov_deg = 90.0f;
    c->render.shadows = 0;
    c->render.draw_viewmodel = 1;
    c->render.draw_players = 1;
    c->render.output_depth = 0;
    c->render.aa_samples = 1;
    c->render.vm_fov_deg = 68.0f;
    c->render.ssao_radius = 16.0f;

    snprintf(c->vprof_dir, sizeof(c->vprof_dir), "%s/vpost", dd);
    snprintf(c->skel_bin, sizeof(c->skel_bin), "%s/cache/cs2_skel.bin", dd);
    snprintf(c->optix_ir, sizeof(c->optix_ir), "out/obj/optix_device.optixir");
}

static inline char* cs2_cfg_trim_(char* s) {
    while (*s && isspace((unsigned char)*s)) ++s;
    size_t n = strlen(s);
    while (n > 0 && isspace((unsigned char)s[n - 1])) s[--n] = '\0';
    if (n >= 2 && ((s[0] == '"' && s[n - 1] == '"') || (s[0] == '\'' && s[n - 1] == '\''))) {
        s[n - 1] = '\0';
        ++s;
    }
    return s;
}

static inline int cs2_cfg_bool_(const char* v) {
    return (strcmp(v, "true") == 0 || strcmp(v, "True") == 0 || strcmp(v, "yes") == 0 || atoi(v) != 0) ? 1 : 0;
}

static inline void cs2_cfg_copy_path_(char* dst, size_t cap, const char* v) {
    const char* dd = getenv("CS2_DATA_DIR") ? getenv("CS2_DATA_DIR") : getenv("CS2SIM_DATA_DIR");
    if (dd && *dd && strncmp(v, "data/", 5) == 0) {
        snprintf(dst, cap, "%s/%s", dd, v + 5);
    } else {
        snprintf(dst, cap, "%s", v);
    }
}

static inline int cs2_config_load_yaml(const char* path, CS2AppConfig* c) {
    if (!path || !c) return -1;
    FILE* f = fopen(path, "r");
    if (!f) return -1;
    char line[1024];
    char sec[64] = "";
    while (fgets(line, sizeof(line), f)) {
        /* Strip # comments (outside quotes) */
        int in_q = 0;
        for (char* p = line; *p; ++p) {
            if (*p == '"' || *p == '\'') in_q = !in_q;
            if (*p == '#' && !in_q) { *p = '\0'; break; }
        }
        int indent = 0;
        while (line[indent] == ' ' || line[indent] == '\t') ++indent;
        char* s = cs2_cfg_trim_(line);
        if (!*s) continue;
        char* colon = strchr(s, ':');
        if (!colon) continue;
        *colon = '\0';
        char* k = cs2_cfg_trim_(s);
        char* v = cs2_cfg_trim_(colon + 1);
        if (indent == 0 && *v == '\0') {
            snprintf(sec, sizeof(sec), "%s", k);
            continue;
        }
        if (strcmp(sec, "sim") == 0) {
            if (strcmp(k, "map") == 0) cs2_cfg_copy_path_(c->map_path, sizeof(c->map_path), v);
            else if (strcmp(k, "num_envs") == 0) c->num_envs = atoi(v);
            else if (strcmp(k, "mode") == 0) c->mode = atoi(v);
            else if (strcmp(k, "ticks_per_frame") == 0) c->ticks_per_frame = atoi(v);
            else if (strcmp(k, "auto_reset") == 0) c->auto_reset = cs2_cfg_bool_(v);
            else if (strcmp(k, "seed") == 0) c->seed = (uint32_t)strtoul(v, NULL, 10);
        } else if (strcmp(sec, "render") == 0) {
            if (strcmp(k, "backend") == 0) {
                if (strcmp(v, "native") == 0) c->backend = 0;
                else if (strcmp(v, "cuda_fast") == 0) c->backend = 1;
                else if (strcmp(v, "optix") == 0) c->backend = 2;
                else c->backend = atoi(v);
            }
            else if (strcmp(k, "width") == 0) c->render.width = atoi(v);
            else if (strcmp(k, "height") == 0) c->render.height = atoi(v);
            else if (strcmp(k, "fov_deg") == 0) { float fv = (float)atof(v); c->render.fov_deg = fv > 0.f ? fv : 90.0f; }
            else if (strcmp(k, "output_depth") == 0) c->render.output_depth = cs2_cfg_bool_(v);
            else if (strcmp(k, "draw_viewmodel") == 0) c->render.draw_viewmodel = cs2_cfg_bool_(v);
            else if (strcmp(k, "draw_players") == 0) c->render.draw_players = cs2_cfg_bool_(v);
            else if (strcmp(k, "shadows") == 0) c->render.shadows = cs2_cfg_bool_(v);
            else if (strcmp(k, "aa_samples") == 0) c->render.aa_samples = atoi(v);
            else if (strcmp(k, "continuous_skinning") == 0) c->render.continuous_skinning = cs2_cfg_bool_(v);
            else if (strcmp(k, "ssao_strength") == 0) c->render.ssao_strength = (float)atof(v);
            else if (strcmp(k, "ssao_radius") == 0) c->render.ssao_radius = (float)atof(v);
            else if (strcmp(k, "bloom_scale") == 0) c->render.bloom_scale = (float)atof(v);
            else if (strcmp(k, "use_vpost_tonemap") == 0) c->render.use_vpost_tonemap = cs2_cfg_bool_(v);
            else if (strcmp(k, "use_vpost_fog") == 0) c->render.use_vpost_fog = cs2_cfg_bool_(v);
            else if (strcmp(k, "use_local_lights") == 0) c->render.use_local_lights = cs2_cfg_bool_(v);
            else if (strcmp(k, "lut_strength") == 0) c->render.lut_strength = (float)atof(v);
            else if (strcmp(k, "contact_ao") == 0) c->render.contact_ao = (float)atof(v);
            else if (strcmp(k, "gamma") == 0 || strcmp(k, "gamma_pow") == 0) c->render.gamma = (float)atof(v);
            else if (strcmp(k, "exposure_override") == 0 || strcmp(k, "exposure_scale") == 0)
                c->render.exposure_override = (float)atof(v);
            else if (strcmp(k, "knife_id") == 0) c->render.knife_id = atoi(v);
            else if (strcmp(k, "weapon_skin") == 0) c->render.weapon_skin = atoi(v);
            else if (strcmp(k, "glove_skin") == 0) c->render.glove_skin = atoi(v);
            else if (strcmp(k, "viewmodel_fov") == 0) c->render.vm_fov_deg = (float)atof(v);
            else if (strcmp(k, "viewmodel_offset") == 0) {
                float ox = 2.5f, oy = 0.0f, oz = -1.5f;
                if (v[0] == '[') ++v;
                if (sscanf(v, "%f , %f , %f", &ox, &oy, &oz) == 3) {
                    c->render.vm_off_x = ox;
                    c->render.vm_off_y = oy;
                    c->render.vm_off_z = oz;
                    c->render.vm_off_custom = 1;
                }
            }
        } else if (strcmp(sec, "assets") == 0) {
            if (strcmp(k, "vprof_dir") == 0) cs2_cfg_copy_path_(c->vprof_dir, sizeof(c->vprof_dir), v);
            else if (strcmp(k, "skel_bin") == 0) cs2_cfg_copy_path_(c->skel_bin, sizeof(c->skel_bin), v);
            else if (strcmp(k, "optix_ir") == 0) cs2_cfg_copy_path_(c->optix_ir, sizeof(c->optix_ir), v);
        }
    }
    fclose(f);
    return 0;
}

#ifdef __cplusplus
}
#endif
