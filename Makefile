# cs2.c -- standalone C/C++/CUDA Counter-Strike 2 engine and raytraced renderer.
# Override GPU=<id> or CUDA_ARCH=sm_XX as needed.

NVCC ?= /usr/local/cuda/bin/nvcc
CXX  ?= g++
CC   ?= cc

DETECTED_CAP := $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '.')
CUDA_ARCH    ?= $(if $(DETECTED_CAP),sm_$(DETECTED_CAP),sm_89)
GPU          ?= 0

WARN     := -Wall -Wextra
INC      := -I src -I third_party
NVFLAGS  := -O3 -arch=$(CUDA_ARCH) -std=c++17 $(INC) -Xcompiler "$(WARN)" --Werror all-warnings
SIMFLAGS := $(NVFLAGS) --fmad=false

BIN := out/bin
OBJ := out/obj

GAME_HDRS   := src/engine/types.h src/game/sim.h src/game/sim.cuh src/game/math.cuh \
               src/game/weapons.cuh src/game/movement.cuh src/game/combat.cuh \
               src/game/grenades.cuh src/game/bots.cuh src/game/tick.cuh
RENDER_HDRS := src/renderer/common.cuh src/renderer/skinning.cuh src/renderer/raytracer.h \
               src/renderer/wavefront.h src/renderer/optix.h src/engine/types.h
TOOL_HDRS   := src/tools/vpk_common.h src/tools/bvh.h src/tools/nav.h src/tools/json.h src/engine/types.h

.PHONY: all clean lib server test

all: $(BIN)/map_compiler $(BIN)/model_compiler $(BIN)/cs2_bench $(BIN)/libcs2.so $(OBJ)/optix_device.optixir

$(BIN) $(OBJ):
	@mkdir -p $@

# ---- Third-party ----
$(OBJ)/miniz.o: third_party/miniz.c third_party/miniz.h | $(OBJ)
	$(CC) -O2 $(WARN) -Werror -DMINIZ_NO_STDIO -c $< -o $@

# ---- Engine & Game ----
$(OBJ)/map_loader.o: src/engine/map_loader.cu src/engine/map_loader.h src/engine/types.h | $(OBJ)
	$(NVCC) $(NVFLAGS) -c $< -o $@

$(OBJ)/sim.o: src/game/sim.cu $(GAME_HDRS) | $(OBJ)
	$(NVCC) $(SIMFLAGS) -c $< -o $@

# ---- Renderer (Native CUDA, Wavefront CUDA, OptiX 9 RT Cores) ----
$(OBJ)/raytracer.o: src/renderer/raytracer.cu $(RENDER_HDRS) | $(OBJ)
	$(NVCC) $(NVFLAGS) -c $< -o $@

$(OBJ)/wavefront.o: src/renderer/wavefront.cu $(RENDER_HDRS) | $(OBJ)
	$(NVCC) $(SIMFLAGS) -Xcompiler "-fPIC" -c $< -o $@

$(OBJ)/optix.o: src/renderer/optix.cu src/renderer/optix.h src/engine/types.h | $(OBJ)
	$(NVCC) -O3 -arch=$(CUDA_ARCH) -std=c++17 -Xcompiler "-fPIC" -I third_party/optix-dev/include $(INC) -c $< -o $@

$(OBJ)/optix_device.optixir: src/renderer/optix_device.cu src/renderer/optix.h src/engine/types.h | $(OBJ)
	$(NVCC) --optix-ir -O3 -arch=$(CUDA_ARCH) -std=c++17 -I third_party/optix-dev/include $(INC) $< -o $@

# ---- Shared C Library (src/engine/cs2.h) ----
LIB_SRCS := src/engine/cs2.cu src/engine/map_loader.cu src/game/sim.cu src/renderer/raytracer.cu
$(BIN)/libcs2.so: $(LIB_SRCS) $(OBJ)/wavefront.o $(OBJ)/optix.o $(GAME_HDRS) $(RENDER_HDRS) src/engine/cs2.h src/engine/config.h src/engine/map_loader.h | $(BIN)
	$(NVCC) $(SIMFLAGS) -Xcompiler "-fPIC" -shared $(LIB_SRCS) $(OBJ)/wavefront.o $(OBJ)/optix.o -o $@.tmp -ldl
	mv -f $@.tmp $@
lib: $(BIN)/libcs2.so

# ---- Tools & Asset Compilers ----
$(BIN)/map_compiler: src/tools/map_compiler.cpp $(OBJ)/miniz.o $(TOOL_HDRS) third_party/tinyexr.h | $(BIN)
	$(CXX) -O3 -std=c++20 -fopenmp -march=native $(WARN) -Werror $(INC) $< $(OBJ)/miniz.o -o $@

$(BIN)/model_compiler: src/tools/model_compiler.cpp $(TOOL_HDRS) | $(BIN)
	$(CXX) -O3 -std=c++20 -fopenmp -march=native $(WARN) -Werror $(INC) $< -o $@

$(BIN)/cs2_bench: src/tools/bench.cu $(OBJ)/sim.o $(OBJ)/raytracer.o $(OBJ)/wavefront.o $(OBJ)/optix.o $(OBJ)/map_loader.o $(OBJ)/optix_device.optixir src/engine/config.h | $(BIN)
	$(NVCC) -O3 -arch=$(CUDA_ARCH) -std=c++17 --fmad=false $(INC) $< $(OBJ)/sim.o $(OBJ)/raytracer.o $(OBJ)/wavefront.o $(OBJ)/optix.o $(OBJ)/map_loader.o -o $@ -ldl

# ---- Live 64 Hz Playable Server ----
$(BIN)/play_server: src/server/play_server.cu $(OBJ)/sim.o $(OBJ)/raytracer.o $(OBJ)/map_loader.o $(GAME_HDRS) $(RENDER_HDRS) src/engine/map_loader.h | $(BIN)
	$(NVCC) $(SIMFLAGS) $< $(OBJ)/sim.o $(OBJ)/raytracer.o $(OBJ)/map_loader.o -o $@.tmp -lnvjpeg
	mv -f $@.tmp $@
server: $(BIN)/play_server

# ---- Zero-VPK Unit & Parity Tests ----
$(BIN)/test_game: src/tests/test_game.cu src/game/sim.cu $(GAME_HDRS) | $(BIN)
	$(NVCC) -O3 -arch=$(CUDA_ARCH) --fmad=false $(INC) $< -o $@

$(BIN)/test_renderer: src/tests/test_renderer.cu src/renderer/raytracer.cu $(RENDER_HDRS) | $(BIN)
	$(NVCC) -O3 -arch=$(CUDA_ARCH) $(INC) src/tests/test_renderer.cu src/renderer/raytracer.cu -o $@

$(BIN)/test_assets: src/tests/test_assets.cu src/engine/map_loader.cu src/engine/map_loader.h src/engine/types.h | $(BIN)
	$(NVCC) $(NVFLAGS) src/tests/test_assets.cu src/engine/map_loader.cu -o $@

test: all $(BIN)/test_game $(BIN)/test_renderer
	CUDA_VISIBLE_DEVICES=$(GPU) ./$(BIN)/test_game
	CUDA_VISIBLE_DEVICES=$(GPU) ./$(BIN)/test_renderer --no-bench
	CUDA_VISIBLE_DEVICES=$(GPU) ./$(BIN)/cs2_bench --synthetic --config config.yaml

clean:
	rm -rf $(OBJ)/*.o $(OBJ)/*.optixir $(BIN)/map_compiler $(BIN)/model_compiler $(BIN)/cs2_bench $(BIN)/libcs2.so $(BIN)/play_server $(BIN)/test_game $(BIN)/test_renderer $(BIN)/test_assets
