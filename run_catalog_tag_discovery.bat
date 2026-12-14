@echo off
setlocal
pushd "%~dp0research\gameplay-analysis" || exit /b 1
where uv >nul 2>&1
if errorlevel 1 (
  echo uv is required. Install uv and try again.
  popd
  exit /b 1
)
set "OUTPUT=outputs\catalog_tag_discovery"
if not "%~1"=="" set "OUTPUT=%~1"
uv sync --locked --python 3.12
if errorlevel 1 goto failed
uv run --locked python -m unittest tests.test_catalog_tag_discovery
if errorlevel 1 goto failed
uv run --locked python experiments/recommendation/catalog_tag_discovery.py --output "%OUTPUT%"
if errorlevel 1 goto failed
echo.
echo Results: %CD%\%OUTPUT%
popd
pause
exit /b 0
:failed
echo.
echo Failed. Check the message above. Existing results are not overwritten.
popd
pause
exit /b 1
