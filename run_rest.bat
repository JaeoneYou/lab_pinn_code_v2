@echo off
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
title LAB PINN - remaining jobs

echo ============================================
echo  [1/4] Disabling sleep and disk timeout
echo ============================================
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0
powercfg /change disk-timeout-ac 0
echo Done. (Restore later: powercfg /change standby-timeout-ac 30)
echo.

echo ============================================
echo  [2/4] GPU check
echo ============================================
py -c "import torch;print('CUDA:',torch.cuda.is_available(),'|',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')"
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
echo.

echo ============================================
echo  [3/4] Running remaining jobs (finished ones are skipped)
echo  About 31 jobs left, roughly 20 hours at 4 concurrent.
echo  Do NOT close this window.
echo ============================================
for /L %%i in (1,1,3) do (
  echo.
  echo ---- attempt %%i started at %%date%% %%time%% ----
  py run_all.py --jobs 4
  echo ---- attempt %%i ended at %%date%% %%time%% ----
)
echo.

echo ============================================
echo  [4/4] Summary
echo ============================================
py summarize.py
echo.
echo All done. Copy the results folder to C:\lab_pinn_code_v2
pause