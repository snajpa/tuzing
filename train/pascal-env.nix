# Older CUDA environment for NVIDIA Pascal (sm_61). Set TZ_NIXPKGS_2411
# to an unpacked nixpkgs 24.11 tree before evaluating this legacy expression.
let
  envPath = builtins.getEnv "TZ_NIXPKGS_2411";
  nixpkgs = if envPath != "" then builtins.toPath envPath else throw "set TZ_NIXPKGS_2411 to an unpacked nixpkgs 24.11 tree";
  pkgs = import nixpkgs {
    system = "x86_64-linux";
    config.allowUnfree = true; # cuda redistributables
  };
  lib = pkgs.lib;
  # Two of torch-bin's inputs are dead weight for single-GPU SFT, and both are
  # expensive in this pin:
  #   * `triton` (a python dependency, used only by torch.compile) fails to
  #     build at all - it ships its own CUDA tools and autoPatchelf chokes; it
  #     is dropped outright;
  #   * `nccl` (a buildInput, used only for multi-GPU collectives) builds from
  #     source compiling kernels for every SM architecture - two hours here with
  #     the GPU idle - so it is replaced by a stub carrying the right soname.
  # The stub matters because torch links libnccl.so.2 at *import* time, and so
  # does anything that imports torch (safetensors' build failed without it).
  # Nothing in this environment ever calls into it: the trainer runs one process
  # with TZ_BACKEND=gloo.
  # Doing this on the derivations (rather than swapping the attributes) is what
  # changes the graph: packageOverrides in this scope do not reach the argument
  # list torch-bin was called with.
  isTriton = d: builtins.match ".*[Tt]riton.*" (d.name or "") != null;
  isNccl = d: builtins.match ".*nccl.*" (d.name or "") != null;
  # Exactly the C symbols torch's own libraries reference from NCCL, taken from
  #   nm -D --undefined-only .../torch/lib/libtorch_cuda.so .../libtorch_python.so \
  #     | awk '{print $NF}' | grep '^nccl' | sort -u
  # (the mangled `_ZN…ProcessGroupNCCL…` entries in that output are torch's own
  # symbols, resolved inside libtorch_cuda.so, and must not be stubbed here).
  # An empty stub is not enough: without these names the loader fails with
  # "libtorch_cuda.so: undefined symbol: nccl…" the moment anything imports
  # torch - which is how this was found (safetensors' tests import torch).
  ncclSymbols = [
    "ncclAllGather" "ncclAllReduce" "ncclBcast" "ncclBroadcast" "ncclCommAbort"
    "ncclCommCount" "ncclCommDeregister" "ncclCommGetAsyncError" "ncclCommInitAll"
    "ncclCommInitRank" "ncclCommInitRankConfig" "ncclCommRegister" "ncclCommSplit"
    "ncclCommUserRank" "ncclGetErrorString" "ncclGetLastError" "ncclGetUniqueId"
    "ncclGetVersion" "ncclGroupEnd" "ncclGroupStart" "ncclRecv"
    "ncclRedOpCreatePreMulSum" "ncclRedOpDestroy" "ncclReduce" "ncclReduceScatter"
    "ncclSend"
  ];
  ncclStub = pkgs.runCommandCC "nccl-stub" { } ''
    mkdir -p $out/lib
    printf '%s\n' ${pkgs.lib.escapeShellArgs (map (s: "void ${s}(void) {}") ncclSymbols)} > stub.c
    $CC -shared -fPIC -Wl,-soname,libnccl.so.2 -o $out/lib/libnccl.so.2 stub.c
  '';
  torchLean = pkgs.python3Packages.torch-bin.overridePythonAttrs (old: {
    dependencies = builtins.filter (d: !(isTriton d)) (old.dependencies or []);
    buildInputs = map (d: if isNccl d then ncclStub else d) (old.buildInputs or []);
    # The derivation's own import check ("pythonImportsCheck = [ \"torch\" ]")
    # is skipped here to keep the rebuild cheap; the real import is exercised by
    # the GPU fine-tune that runs in this environment.
    pythonImportsCheck = [];
  });
in
# `transformers`/`accelerate` depend on `torch`, which in nixpkgs is a source
# build; asking for `torch-bin` next to them puts two torch distributions in one
# env and the build dies on a functorch collision. Point `torch` at the wheel.
(pkgs.python3.override {
  packageOverrides = self: super: { torch = torchLean; };
}).withPackages (ps: with ps; [
  torch              # == torch-bin (triton-free) via the override above
  transformers
  accelerate
  safetensors
  huggingface-hub
  sentencepiece
  protobuf
  numpy
  tqdm
  pyyaml
])
