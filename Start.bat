@echo off
cd /d "%~dp0"
echo Starting CivicSense AI. First launch prepares the local dataset. Please wait...
runtime\python.exe -EsB portable.py
if errorlevel 1 pause
