{
  description = "tuzing: full-parameter SFT environment for the 9B operator model";

  # Pin the toolchain. `nix flake lock` records the exact revision; the same
  # flake is used on this host and on the rented GPU instance.
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-25.05";

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs {
        inherit system;
        config.allowUnfree = true; # cuda redistributables
      };
      # `transformers`/`accelerate` depend on `torch`, which in nixpkgs is a
      # source build. Asking for `torch-bin` next to them puts two torch
      # distributions in one env and the env fails to build with a functorch
      # collision. Point `torch` at the prebuilt wheel instead.
      python = (pkgs.python3.override {
        packageOverrides = self: super: { torch = super.torch-bin; };
      }).withPackages (ps: with ps; [
        torch              # == torch-bin via the override above
        transformers
        accelerate
        datasets
        safetensors
        huggingface-hub
        sentencepiece
        protobuf
        numpy
        tqdm
        pyyaml
      ]);
    in {
      devShells.${system}.default = pkgs.mkShell {
        packages = [ python pkgs.git pkgs.curl pkgs.rsync pkgs.gnumake ];
        shellHook = ''
          export HF_HOME="''${HF_HOME:-$PWD/.hf}"
          echo "tuzing training shell ready: $(python -c 'import torch; print(torch.__version__)')"
        '';
      };

      packages.${system}.default = pkgs.writeShellScriptBin "tuzing-train" ''
        exec ${python}/bin/python ${./train.py} "$@"
      '';

    };
}
