build_dir := "build"
build_type := "Release"

# torch's JIT builds need the toolkit location; common/harness.py auto-detects
# TORCH_CUDA_ARCH_LIST from the active GPU unless you override it in your env.
export CUDA_HOME := env("CUDA_HOME", "/usr/local/cuda")

# List available recipes
default:
    @just --list

# Configure CMake and link compile_commands.json for clangd
configure:
    cmake -S . -B {{build_dir}} -DCMAKE_BUILD_TYPE={{build_type}}
    ln -sf {{build_dir}}/compile_commands.json .

# Build all targets
build: configure
    cmake --build {{build_dir}} -j

# Build and run a standalone kernel program, e.g. `just run vec_add`
run name: build
    ./{{build_dir}}/{{name}}

# Check a kernel against torch and benchmark it, e.g. `just test vec_add`
test name:
    uv run python -m {{name}}.test

# Remove build artifacts
clean:
    rm -rf {{build_dir}} compile_commands.json

# Open the kernel explorer notebook
nb:
    uv run marimo edit --no-token --watch notebook.py
