#########################
 Wasm Build Instructions
#########################

Try a Jupyter Lite demo of xeus-cpp by clicking

.. image:: https://jupyterlite.rtfd.io/en/latest/_static/badge.svg
   :target: https://compiler-research.github.io/CppInterOp/lab/index.html
   :alt: lite-badge

************************************
 CppInterOp Wasm Build Instructions
************************************

This document first starts with the instructions on how to build a wasm
build of CppInterOp. Before we start it should be noted that unlike the
non wasm version of CppInterOp we currently only support the Clang-REPL
backend using llvm>20. We will first make folder to
build our wasm build of CppInterOp. This can be done by executing the
following command

.. code:: bash

   mkdir CppInterOp-wasm

Now move into this directory using the following command

.. code:: bash

   cd ./CppInterOp-wasm

To create a wasm build of CppInterOp we make use of the emsdk toolchain.
This can be installed by executing (we only currently support version
6.0.8)

.. code:: bash

   git clone --depth=1 https://github.com/emscripten-core/emsdk.git
   ./emsdk/emsdk install  6.0.8

and to activate the emsdk environment on Linux and osx execute 
(we are defining SYSROOT_PATH for use later)

.. code:: bash

   ./emsdk/emsdk activate 6.0.8
   source ./emsdk/emsdk_env.sh
   export SYSROOT_PATH=$EMSDK/emsdk/upstream/emscripten/cache/sysroot

and on Windows execute in Powershell

.. code:: powershell

   .\emsdk\emsdk activate 6.0.8
   .\emsdk\emsdk_env.ps1
   $env:SYSROOT_PATH="$env:EMSDK/upstream/emscripten/cache/sysroot"

Now clone the 23.x release of the LLVM project repository and CppInterOp

.. code:: bash

   git clone --depth=1 --branch release/23.x https://github.com/llvm/llvm-project.git
   git clone --depth=1 git@github.com:compiler-research/ci-workflows.git
   git clone --depth=1 https://github.com/compiler-research/CppInterOp.git

Now move into the cloned llvm-project folder and apply the required patches. On Linux and osx this
executing

.. code:: bash

   cd ./llvm-project/
   git apply -v ../ci-workflows/recipes/llvm-wasm/patches/emscripten-clang23-*.patch

On Windows execute the following

.. code:: powershell

   cd .\llvm-project\
   cp -r ..\ci-workflows\recipes\llvm-wasm\patches\emscripten-clang23*
   git apply -v emscripten-clang23-1-enable_exception_handling.patch

We are now in a position to build an emscripten build of llvm by executing the following on Linux
and osx

.. code:: bash

   mkdir build
   cd build
   emcmake cmake -G Ninja -DCMAKE_BUILD_TYPE=Release \
                 -DLLVM_HOST_TRIPLE=wasm32-unknown-emscripten \
                 -DLLVM_TARGETS_TO_BUILD="WebAssembly" \
                 -DLLVM_ENABLE_LIBEDIT=OFF \
                 -DLLVM_ENABLE_PROJECTS="clang;lld" \
                 -DLLVM_ENABLE_ZSTD=OFF \
                 -DLLVM_ENABLE_LIBXML2=OFF \
                 -DCLANG_ENABLE_STATIC_ANALYZER=OFF \
                 -DCLANG_ENABLE_ARCMT=OFF \
                 -DCLANG_ENABLE_BOOTSTRAP=OFF \
                 -DCMAKE_CXX_FLAGS="-Dwait4=__syscall_wait4" \
                 -DLLVM_INCLUDE_BENCHMARKS=OFF                   \
                 -DLLVM_INCLUDE_EXAMPLES=OFF                     \
                 -DLLVM_ENABLE_THREADS=OFF                       \
                 -DLLVM_BUILD_TOOLS=OFF                          \
                 -DLLVM_ENABLE_LIBPFM=OFF                        \
                 -DCLANG_BUILD_TOOLS=OFF                         \
                 -DCMAKE_C_FLAGS_RELEASE="-Oz -g0 -DNDEBUG -mno-tail-call" \
                 -DCMAKE_CXX_FLAGS_RELEASE="-Oz -g0 -DNDEBUG -mno-tail-call" \
		 -DCMAKE_EXE_LINKER_FLAGS="-mno-tail-call" \
                 -DLLVM_ENABLE_LTO=Full \
                 -DCROSS_TOOLCHAIN_FLAGS_NATIVE="-DCMAKE_C_COMPILER=clang;-DCMAKE_CXX_COMPILER=clang++" \
                 ../llvm
   EMCC_CFLAGS=" -fwasm-exceptions" emmake ninja ClangReplInterpreterTests
   node ./tools/clang/unittests/Interpreter/ClangReplInterpreterTests.js

or executing

.. code:: powershell

   mkdir build
   cd build
   emcmake cmake -G Ninja -DCMAKE_BUILD_TYPE=Release `
                        -DLLVM_HOST_TRIPLE=wasm32-unknown-emscripten `
                        -DLLVM_TARGETS_TO_BUILD="WebAssembly" `
                        -DLLVM_ENABLE_LIBEDIT=OFF `
                        -DLLVM_ENABLE_PROJECTS="clang;lld" `
                        -DLLVM_ENABLE_ZSTD=OFF `
                        -DLLVM_ENABLE_LIBXML2=OFF `
                        -DCLANG_ENABLE_STATIC_ANALYZER=OFF `
                        -DCLANG_ENABLE_ARCMT=OFF `
                        -DCLANG_ENABLE_BOOTSTRAP=OFF `
                        -DCMAKE_CXX_FLAGS="-Dwait4=__syscall_wait4" `
                        -DLLVM_INCLUDE_BENCHMARKS=OFF                   `
                        -DLLVM_INCLUDE_EXAMPLES=OFF                     `
                        -DLLVM_ENABLE_THREADS=OFF                       `
                        -DLLVM_BUILD_TOOLS=OFF                          `
                        -DLLVM_ENABLE_LIBPFM=OFF                        `
                        -DCLANG_BUILD_TOOLS=OFF                         `
                        -DCMAKE_C_FLAGS_RELEASE="-Oz -g0 -DNDEBUG -mno-tail-call" `
                        -DCMAKE_CXX_FLAGS_RELEASE="-Oz -g0 -DNDEBUG -mno-tail-call" `
			-DCMAKE_EXE_LINKER_FLAGS="-mno-tail-call" `
                        -DLLVM_ENABLE_LTO=Full `
                        -DCROSS_TOOLCHAIN_FLAGS_NATIVE="-DCMAKE_C_COMPILER=clang;-DCMAKE_CXX_COMPILER=clang++" `
                        ..\llvm
   $env:EMCC_CFLAGS="-fwasm-exceptions"
   emmake ninja ClangReplInterpreterTests
   node ./tools/clang/unittests/Interpreter/ClangReplInterpreterTests.js
   $env:EMCC_CFLAGS=""

on Windows. Once this finishes building we need to take note of where we built our llvm build.
This can be done by executing the following on Linux and osx

.. code:: bash

   export LLVM_BUILD_DIR=$PWD


and

.. code:: powershell

   $env:PWD_DIR= $PWD.Path
   $env:LLVM_BUILD_DIR="$env:PWD_DIR"


on Windows. We can move onto building the wasm version of CppInterOp. We will do
this within a Conda environment. We can achieve this by executing
(assumes you have micromamba installed and that your shell is
initialised for the micromamba install)

.. code:: bash

   cd ../../CppInterOp/
   micromamba create -f environment-wasm.yml --platform=emscripten-wasm32 -c https://prefix.dev/emscripten-forge/6x -c https://prefix.dev/conda-forge
   micromamba activate CppInterOp-wasm

You will also want to set a few environment variables. On Linux and osx you define them as follows

.. code:: bash

   export PREFIX=$CONDA_PREFIX
   export CMAKE_PREFIX_PATH=$PREFIX
   export CMAKE_SYSTEM_PREFIX_PATH=$PREFIX

and

.. code:: powershell

   $env:PREFIX="$env:MAMBA_ROOT_PREFIX/envs/CppInterOp-wasm"
   $env:CMAKE_PREFIX_PATH=$env:PREFIX
   $env:CMAKE_SYSTEM_PREFIX_PATH=$env:PREFIX

on Windows.

Now to build and test your Emscripten build of CppInterOp on Linux and osx execute the following
(BUILD_SHARED_LIBS=ON is only needed if building xeus-cpp, as CppInterOp can be built as an Emscripten static library)

.. code:: bash

   mkdir build
   cd ./build/
   emcmake cmake -G Ninja  -DCMAKE_BUILD_TYPE=Release    \
                 -DLLVM_DIR=$LLVM_BUILD_DIR/lib/cmake/llvm      \
                 -DLLD_DIR=$LLVM_BUILD_DIR/lib/cmake/lld     \
                 -DClang_DIR=$LLVM_BUILD_DIR/lib/cmake/clang     \
                 -DBUILD_SHARED_LIBS=ON                      \
                 -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=ON            \
                 -DCMAKE_INSTALL_PREFIX=$PREFIX         \
                 -DSYSROOT_PATH=$SYSROOT_PATH                                   \
                 ../
   emmake ninja check-cppinterop

To build and test your Emscripten build of CppInterOp on Windows execute the following
(BUILD_SHARED_LIBS=ON is only needed if building xeus-cpp, as CppInterOp can be built as an Emscripten static library)

.. code:: powershell

   mkdir build
   cd ./build/
   emcmake cmake -G Ninja -DCMAKE_BUILD_TYPE=Release    `
                -DLLVM_DIR="$env:LLVM_BUILD_DIR\lib\cmake\llvm"        `
                -DLLD_DIR="$env:LLVM_BUILD_DIR\lib\cmake\lld"        `
                -DClang_DIR="$env:LLVM_BUILD_DIR\lib\cmake\clang"    `
                -DBUILD_SHARED_LIBS=ON                      `
                -DCMAKE_INSTALL_PREFIX="$env:PREFIX"      `
                -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=ON            `
                -DLLVM_ENABLE_WERROR=On                      `
                -DSYSROOT_PATH="$env:SYSROOT_PATH"                     `
                ..\
   emmake ninja check-cppinterop

It is possible to run the Emscripten tests in a headless browser. To do this we will first move to the tests directory

.. code:: bash

   cd ./unittests/CppInterOp/

We will run our tests in a fresh installed browser. Installing the browsers, and running the tests within the installed browsers will be platform dependent. To do this for Chrome and Firefox on MacOS execute the following

.. code:: bash

   wget "https://download.mozilla.org/?product=firefox-latest&os=osx&lang=en-US" -O Firefox-latest.dmg
   hdiutil attach Firefox-latest.dmg
   cp -r /Volumes/Firefox/Firefox.app $PWD
   hdiutil detach /Volumes/Firefox
   cd ./Firefox.app/Contents/MacOS/
   export PATH="$PWD:$PATH"
   cd -

   wget https://dl.google.com/chrome/mac/stable/accept_tos%3Dhttps%253A%252F%252Fwww.google.com%252Fintl%252Fen_ph%252Fchrome%252Fterms%252F%26_and_accept_tos%3Dhttps%253A%252F%252Fpolicies.google.com%252Fterms/googlechrome.pkg
   pkgutil --expand-full googlechrome.pkg google-chrome
   cd ./google-chrome/GoogleChrome.pkg/Payload/Google\ Chrome.app/Contents/MacOS/
   export PATH="$PWD:$PATH"
   cd -

   echo "Running CppInterOpTests in Firefox"
   emrun --browser="firefox" --kill_exit --timeout 60 --browser-args="--headless"  CppInterOpTests.html
   echo "Running DynamicLibraryManagerTests in Firefox"
   emrun --browser="firefox" --kill_exit --timeout 60 --browser-args="--headless"  DynamicLibraryManagerTests.html
   echo "Running CppInterOpTests in Google Chrome"
   emrun --browser="Google Chrome" --kill_exit --timeout 60 --browser-args="--headless --no-sandbox"  CppInterOpTests.html
   echo "Running DynamicLibraryManagerTests in Google Chrome"          
   emrun --browser="Google Chrome" --kill_exit --timeout 60 --browser-args="--headless --no-sandbox"  DynamicLibraryManagerTests.html

To run tests in Safari you can make use of safaridriver. How to enable this will depend on
your MacOS operating system, and is best to consult `safaridriver <https://developer.apple.com/documentation/webkit/testing-with-webdriver-in-safari>`_. You will also need to install the Selenium
python package. This only needs to be enable once, and then you can execute the following to run the tests in Safari

.. code:: bash

   echo "Running CppInterOpTests in Safari"
   emrun --no_browser --kill_exit --timeout 60 --browser-args="--headless --no-sandbox"  CppInterOpTests.html &
   python ../../../scripts/browser_tests_safari.py CppInterOpTests.html
   echo "Running DynamicLibraryManagerTests in Safari"          
   emrun --no_browser --kill_exit --timeout 60 --browser-args="--headless --no-sandbox"  DynamicLibraryManagerTests.html &
   python ../../../scripts/browser_tests_safari.py DynamicLibraryManagerTests.html

To do this on Ubuntu x86 execute the following

.. code:: bash

   wget https://dl.google.com/linux/direct/google-chrome-stable_current_amd64.deb
   dpkg-deb -x google-chrome-stable_current_amd64.deb $PWD/chrome
   cd ./chrome/opt/google/chrome/
   export PATH="$PWD:$PATH"
   cd -

   wget https://ftp.mozilla.org/pub/firefox/releases/138.0.1/linux-x86_64/en-GB/firefox-138.0.1.tar.xz
   tar -xJf firefox-138.0.1.tar.xz
   cd ./firefox
   export PATH="$PWD:$PATH"
   cd -

   echo "Running CppInterOpTests in Firefox"
   emrun --browser="firefox" --kill_exit --timeout 60 --browser-args="--headless"  CppInterOpTests.html
   echo "Running DynamicLibraryManagerTests in Firefox"
   emrun --browser="firefox" --kill_exit --timeout 60 --browser-args="--headless"  DynamicLibraryManagerTests.html
   echo "Running CppInterOpTests in Google Chrome"
   emrun --browser="google-chrome" --kill_exit --timeout 60 --browser-args="--headless --no-sandbox"  CppInterOpTests.html
   echo "Running DynamicLibraryManagerTests in Google Chrome"          
   emrun --browser="google-chrome" --kill_exit --timeout 60 --browser-args="--headless --no-sandbox"  DynamicLibraryManagerTests.html

and on Ubuntu Arm execute the following (Google Chrome is not available on Ubuntu arm,
so we currently only run the tests using Firefox on this platform, unlike other plaforms)

.. code:: bash

   wget https://ftp.mozilla.org/pub/firefox/releases/138.0.1/linux-aarch64/en-GB/firefox-138.0.1.tar.xz
   tar -xJf firefox-138.0.1.tar.xz
   cd ./firefox
   export PATH="$PWD:$PATH"
   cd -

   echo "Running CppInterOpTests in Firefox"
   emrun --browser="firefox" --kill_exit --timeout 60 --browser-args="--headless"  CppInterOpTests.html
   echo "Running DynamicLibraryManagerTests in Firefox"
   emrun --browser="firefox" --kill_exit --timeout 60 --browser-args="--headless"  DynamicLibraryManagerTests.html

To do this on Windows x86 execute the following

.. code:: powershell

   Invoke-WebRequest -Uri "https://commondatastorage.googleapis.com/chromium-browser-snapshots/Win/1411573/chrome-win.zip" -OutFile "$PWD\chrome-win.zip" -Verbose
   Expand-Archive -Path "$PWD\chrome-win.zip" -DestinationPath "$PWD" -Force -Verbose
   Invoke-WebRequest -Uri "https://download.mozilla.org/?product=firefox-latest-ssl&os=win64&lang=en-US" -OutFile "firefox-setup.exe" -Verbose
   & "C:\Program Files\7-Zip\7z.exe" x "firefox-setup.exe"
   $env:PATH="$PWD\core;$PWD\chrome-win;$env:PATH"
   echo "Running CppInterOpTests in Firefox"
   python.exe $env:EMSDK/upstream/emscripten/emrun.py --browser="firefox.exe" --kill_exit --timeout 60 --browser-args="--headless"  CppInterOpTests.html
   echo "Running DynamicLibraryManagerTests in Firefox"
   python.exe $env:EMSDK/upstream/emscripten/emrun.py --browser="firefox.exe" --kill_exit --timeout 60 --browser-args="--headless"  DynamicLibraryManagerTests.html
   echo "Running CppInterOpTests in Chromium"
   python.exe $env:EMSDK/upstream/emscripten/emrun.py --browser="chrome.exe" --kill_exit --timeout 60 --browser-args="--headless --no-sandbox"  CppInterOpTests.html
   echo "Running DynamicLibraryManagerTests in Chromium"
   python.exe $env:EMSDK/upstream/emscripten/emrun.py --browser="chrome.exe" --kill_exit --timeout 60 --browser-args="--headless --no-sandbox"  DynamicLibraryManagerTests.html

Assuming it passes all test you can install by executing the following. 

.. code:: bash

   emmake ninja install

## Xeus-cpp-lite Wasm Build Instructions

A project which makes use of the wasm build of CppInterOp is xeus-cpp.
xeus-cpp is a C++ Jupyter kernel. Assuming you are in the CppInterOp
build folder, you can build the wasm version of xeus-cpp on Linux/MacOS 
by executing (replace LLVM_VERSION with the version of llvm you are building against)

.. code:: bash

   cd ../..
   git clone --depth=1 https://github.com/compiler-research/xeus-cpp.git
   export LLVM_VERSION=23
   cd ./xeus-cpp
   mkdir build
   cd build
   emcmake cmake -G Ninja \
           -DCMAKE_BUILD_TYPE=Release                                     \
           -DCMAKE_PREFIX_PATH=$PREFIX                                    \
           -DCMAKE_INSTALL_PREFIX=$PREFIX                                 \
           -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=ON                         \
	   -DXEUS_CPP_RESOURCE_DIR="$LLVM_BUILD_DIR/lib/clang/$LLVM_VERSION" \
           -DSYSROOT_PATH=$SYSROOT_PATH                                   \
           ..
   emmake ninja install

and on Windows by executing 

.. code:: powershell

   cd ..\..
   git clone --depth=1 https://github.com/compiler-research/xeus-cpp.git
   $env:LLVM_VERSION=23
   cd .\xeus-cpp
   mkdir build
   cd build
   emcmake cmake -G Ninja`
           -DCMAKE_BUILD_TYPE=Release                                     `
           -DCMAKE_PREFIX_PATH="$env:PREFIX"                              `
           -DCMAKE_INSTALL_PREFIX="$env:PREFIX"                           `
           -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=ON                         `
	   -DXEUS_CPP_RESOURCE_DIR="$env:LLVM_BUILD_DIR/lib/clang/$env:LLVM_VERSION" `
           -DSYSROOT_PATH="$env:SYSROOT_PATH"                              `
           ..
   emmake ninja install

To build and test Jupyter Lite with this kernel locally on Linux/MacOS you can execute the following

.. code:: bash

   cd ../..
   micromamba create -n xeus-lite-host jupyterlite-core jupyterlite-xeus jupyter_server jupyterlab notebook python-libarchive-c -c conda-forge
   micromamba activate xeus-lite-host
   jupyter lite serve --XeusAddon.prefix=$PREFIX \
                      --contents xeus-cpp/notebooks/xeus-cpp-lite-demo.ipynb \
                      --contents xeus-cpp/notebooks/tinyraytracer.ipynb \
                      --contents xeus-cpp/notebooks/images/marie.png \ 
                      --contents xeus-cpp/notebooks/audio/audio.wav \
                      --XeusAddon.mounts="$PREFIX/share/xeus-cpp/tagfiles:/share/xeus-cpp/tagfiles" \
                      --XeusAddon.mounts="$PREFIX/etc/xeus-cpp/tags.d:/etc/xeus-cpp/tags.d"

and on Windows execute

.. code:: powershell

   cd ..\..
   micromamba create -n xeus-lite-host jupyterlite-core jupyterlite-xeus jupyter_server jupyterlab notebook python-libarchive-c -c conda-forge
   micromamba activate xeus-lite-host
   jupyter lite serve --XeusAddon.prefix="$env:PREFIX" `
                      --contents xeus-cpp/notebooks/xeus-cpp-lite-demo.ipynb `
                      --contents xeus-cpp/notebooks/tinyraytracer.ipynb `
                      --contents xeus-cpp/notebooks/images/marie.png ` 
                      --contents xeus-cpp/notebooks/audio/audio.wav `
                      --XeusAddon.mounts="$env:PREFIX/share/xeus-cpp/tagfiles:/share/xeus-cpp/tagfiles" `
                      --XeusAddon.mounts="$env:PREFIX/etc/xeus-cpp/tags.d:/etc/xeus-cpp/tags.d"
