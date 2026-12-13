@echo off
rem Launch StarStax with a console window (useful to see errors).
cd /d "%~dp0"
python -m starstax %*
