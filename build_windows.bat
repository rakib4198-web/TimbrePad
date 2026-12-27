cmake -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
echo VST3 is in build\TimbrePad_artefacts\Release\VST3
pause
