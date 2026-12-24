{
  description = "Development environment for CppJIT, the Python-C++ interoperability package based on CppInterOp";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs =
    { self, nixpkgs }:
    let
      lib = nixpkgs.lib;

      # No x86_64-darwin: nixpkgs dropped it in 26.11.
      systems = [
        "x86_64-linux"
        "aarch64-linux"
        "aarch64-darwin"
      ];
      forAllSystems = f: lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});

      # The CMake build follows CppInterOp's main branch; a flake needs a fixed
      # revision and its hash, so this one is pinned. Bump both together (the
      # source is named after the revision, so a stale hash fails).
      cppinteropRev = "a893a842d1cda9663793d4032f12dc8026cfaf88";
      cppinteropHash = "sha256-R9p0crvSx8ZXfLry8BGMBID56PBE6fxdT5cuhn330HI=";

      # Supported LLVMs (CPPJIT_LLVM_VERSION_MIN/_MAX); the newest is the default.
      llvmVariants = pkgs: {
        default = pkgs.llvmPackages_23;
        llvm22 = pkgs.llvmPackages_22;
      };

      # CppInterOp (clang-repl backend), configured like cmake/AddCppInterOp.cmake.
      mkCppInterOp =
        pkgs: llvmPackages:
        pkgs.stdenv.mkDerivation {
          pname = "cppinterop";
          version = "0-unstable-${builtins.substring 0 7 cppinteropRev}";

          src = pkgs.fetchFromGitHub {
            name = "cppinterop-${cppinteropRev}-source";
            owner = "compiler-research";
            repo = "CppInterOp";
            rev = cppinteropRev;
            hash = cppinteropHash;
          };

          nativeBuildInputs = [ pkgs.cmake ];
          buildInputs = [ llvmPackages.llvm ];

          cmakeFlags = [
            "-DBUILD_SHARED_LIBS=ON"
            "-DCPPINTEROP_ENABLE_TESTING=OFF"
            "-DCPPINTEROP_USE_CLING=OFF"
            "-DCPPINTEROP_USE_REPL=ON"
            "-DLLVM_DIR=${llvmPackages.llvm.dev}/lib/cmake/llvm"
            "-DClang_DIR=${llvmPackages.clang-unwrapped.dev}/lib/cmake/clang"
          ];

          # Consumers must use the LLVM (and clang headers) this library embeds.
          passthru = {
            inherit llvmPackages;
            clangResourceDir = "${llvmPackages.clang-unwrapped.lib}/lib/clang/${lib.versions.major llvmPackages.llvm.version}";
          };

          meta = {
            description = "Clang-based C++ interoperability library (clang-repl backend)";
            homepage = "https://github.com/compiler-research/CppInterOp";
            license = with lib.licenses; [
              asl20
              llvm-exception
            ];
          };
        };

      # Environment for building cppjit and running its test suite:
      #
      #   nix develop
      #   cmake -S . -B build $CMAKE_ARGS -DCMAKE_BUILD_TYPE=Debug
      #   cmake --build build -j$(nproc)
      #   cmake --install build --prefix python   # extension next to the sources
      #   make -C test -j$(nproc)                 # C++ side of the tests
      #   PYTHONPATH=$PWD/python pytest -n auto
      #
      # or install into a virtualenv on top of the shell's Python:
      #
      #   python -m venv --system-site-packages .venv && source .venv/bin/activate
      #   pip install --no-build-isolation .
      #
      # Provided environment variables:
      #   - CMAKE_ARGS : flags for configuring with CMake, also read by pip
      mkDevShell =
        pkgs: llvmPackages:
        let
          cppinterop = mkCppInterOp pkgs llvmPackages;

          # The embedded clang isn't the nix-wrapped compiler, so it finds no
          # C++ or libc headers. Use the shell gcc's, so JIT'd code stays
          # ABI-compatible with what gcc builds; as system headers, or clang
          # errors on gcc's <cmath> (-Winvalid-constexpr).
          gcc = pkgs.stdenv.cc.cc;
          arch = pkgs.stdenv.hostPlatform.config;
          toolchainIncludes = lib.concatStringsSep ":" [
            "${gcc}/include/c++/${gcc.version}"
            "${gcc}/include/c++/${gcc.version}/${arch}"
            "${gcc}/include/c++/${gcc.version}/backward"
            "${lib.getDev pkgs.stdenv.cc.libc}/include"
          ];

          python = pkgs.python3.withPackages (
            ps:
            [
              ps.pip
              ps.scikit-build-core
            ]
            ++ [
              # requirements.txt
              ps.numba
              ps.numpy
              ps.psutil
              ps.pytest
              ps.pytest-xdist
            ]
          );

          # cmake/AddCppInterOp.cmake looks for clang's builtin headers under
          # ${LLVM_LIBRARY_DIR}/clang, but nixpkgs installs clang separately:
          # join both lib dirs and re-point LLVMConfig.cmake's LLVM_LIBRARY_DIR.
          llvmVersion = llvmPackages.llvm.version;
          llvmLib = pkgs.symlinkJoin {
            name = "llvm-lib-with-clang-${llvmVersion}";
            paths = [
              llvmPackages.llvm.lib
              llvmPackages.clang-unwrapped.lib
            ];
          };
          llvmCMakeDir = pkgs.runCommand "llvm-cmake-dir-${llvmVersion}" { } ''
            mkdir -p $out
            ln -s ${llvmPackages.llvm.dev}/lib/cmake/llvm/* $out/
            rm $out/LLVMConfig.cmake
            substitute ${llvmPackages.llvm.dev}/lib/cmake/llvm/LLVMConfig.cmake $out/LLVMConfig.cmake \
              --replace-fail 'set(LLVM_LIBRARY_DIR "${llvmPackages.llvm.lib}/lib' \
                             'set(LLVM_LIBRARY_DIR "${llvmLib}/lib'
          '';

          cmakeArgs = [
            "-DLLVM_DIR=${llvmCMakeDir}"
            "-DClang_DIR=${llvmPackages.clang-unwrapped.dev}/lib/cmake/clang"
            # The pinned source from the store, instead of a configure-time clone.
            "-DCPPINTEROP_SOURCE_DIR=${cppinterop.src}"
          ];
        in
        pkgs.mkShell {
          packages = [
            pkgs.cmake
            pkgs.ninja
            python
          ];

          # LLVM, clang and what LLVMExports.cmake references; as buildInputs,
          # the linker wrapper puts them in the RPATH.
          buildInputs = [
            llvmPackages.llvm
            llvmPackages.clang-unwrapped.lib
            pkgs.zlib
            pkgs.zstd
            pkgs.libxml2
            pkgs.libffi
          ];

          env.CMAKE_ARGS = builtins.concatStringsSep " " cmakeArgs;

          # nixpkgs' numpy uses an OpenMP OpenBLAS that maps 128 MB per core at
          # import. On many cores that pushes JIT modules over 2 GB apart, and
          # code that can throw fails to link ("out of range of Delta32 fixup").
          # OpenMP builds ignore OPENBLAS_NUM_THREADS.
          env.OMP_NUM_THREADS = "1";

          shellHook = ''
            export CPLUS_INCLUDE_PATH="${toolchainIncludes}''${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
          '';
        };
    in
    {
      packages = forAllSystems (
        pkgs:
        let
          llvm = llvmVariants pkgs;
        in
        {
          cppinterop = mkCppInterOp pkgs llvm.default;
          cppinterop-llvm22 = mkCppInterOp pkgs llvm.llvm22;
          default = self.packages.${pkgs.stdenv.hostPlatform.system}.cppinterop;
        }
      );

      devShells = forAllSystems (
        pkgs:
        let
          llvm = llvmVariants pkgs;
        in
        {
          default = mkDevShell pkgs llvm.default;
          llvm22 = mkDevShell pkgs llvm.llvm22;
        }
      );
    };
}
