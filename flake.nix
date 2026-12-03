{
  description = "Jiku - desktop orchestration daemon and CLI/MCP controller for Koma";

  nixConfig = {
    extra-substituters = [
      "https://komawm.cachix.org"
    ];
    extra-trusted-public-keys = [
      "komawm.cachix.org-1:7wdl1Turej+CDmCxfK7pOzKASNDzKDQjWMQUbEp5Csg="
    ];
  };

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
    flake-utils.url = "github:numtide/flake-utils";
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    crane.url = "github:ipetkov/crane";
  };

  outputs = { self, nixpkgs, flake-utils, rust-overlay, crane }:
    let
      supportedSystems = [
        "x86_64-linux"
        "aarch64-linux"
      ];

      perSystem = flake-utils.lib.eachSystem supportedSystems (system:
        let
          pkgs = import nixpkgs {
            inherit system;
            overlays = [ (import rust-overlay) ];
          };

          rustToolchain = pkgs.rust-bin.fromRustupToolchainFile ./rust-toolchain.toml;
          craneLib = (crane.mkLib pkgs).overrideToolchain rustToolchain;

          src = pkgs.lib.fileset.toSource {
            root = ./.;
            fileset = pkgs.lib.fileset.unions [
              (craneLib.fileset.commonCargoSources ./.)
              ./examples
              ./resources
              ./skills
              ./LICENSE
            ];
          };

          cargoToml = builtins.fromTOML (builtins.readFile ./Cargo.toml);
          version = cargoToml.workspace.package.version or "0.0.2";

          commonArgs = {
            inherit src version;
            pname = "jiku";
            strictDeps = true;
            cargoExtraArgs = "--locked -p jikud -p jiku";
          };

          cargoArtifacts = craneLib.buildDepsOnly commonArgs;

          jiku = craneLib.buildPackage (commonArgs // {
            inherit cargoArtifacts;
            doCheck = false;

            postInstall = ''
              install -Dm644 resources/jikud.service "$out/lib/systemd/user/jikud.service"
              substituteInPlace "$out/lib/systemd/user/jikud.service" \
                --replace-fail "/usr/bin/jikud" "$out/bin/jikud"

              install -Dm644 examples/config.toml "$out/share/doc/jiku/examples/config.toml"
              install -Dm644 examples/config.lua "$out/share/doc/jiku/examples/config.lua"
              install -Dm644 examples/init.lua "$out/share/doc/jiku/examples/init.lua"
              install -Dm644 LICENSE "$out/share/licenses/jiku/LICENSE"
            '';

            meta = with pkgs.lib; {
              description = "Desktop orchestration daemon and CLI/MCP controller for Koma";
              homepage = "https://github.com/komawm/jiku";
              license = licenses.gpl3Plus;
              mainProgram = "jiku";
              platforms = platforms.linux;
            };
          });
        in
        {
          packages = {
            default = jiku;
            jiku = jiku;
          };

          apps = {
            default = flake-utils.lib.mkApp {
              drv = jiku;
              name = "jiku";
            };
            jiku = flake-utils.lib.mkApp {
              drv = jiku;
              name = "jiku";
            };
            jikud = flake-utils.lib.mkApp {
              drv = jiku;
              name = "jikud";
            };
          };

          checks = {
            inherit jiku;
          };

          devShells.default = craneLib.devShell {
            checks = self.checks.${system};
            packages = with pkgs; [
              just
              cargo-deny
              actionlint
              shellcheck
              python3
            ];
          };

          formatter = pkgs.nixpkgs-fmt;
        });

      jikuModule = { config, lib, pkgs, ... }:
        let
          cfg = config.services.jikud;
        in
        {
          options.services.jikud = {
            enable = lib.mkEnableOption "Jiku desktop orchestration daemon for Koma";

            package = lib.mkOption {
              type = lib.types.package;
              default = self.packages.${pkgs.stdenv.hostPlatform.system}.jiku;
              defaultText = lib.literalExpression "inputs.jiku.packages.\${pkgs.stdenv.hostPlatform.system}.jiku";
              description = "The Jiku package providing jikud and jiku.";
            };
          };

          config = lib.mkIf cfg.enable {
            environment.systemPackages = [ cfg.package ];
            systemd.packages = [ cfg.package ];
          };
        };
    in
    perSystem // {
      nixosModules = {
        default = jikuModule;
        jiku = jikuModule;
      };
    };
}
