@echo off
rem 启动 Alpha158 全量计算：双击 = 跑全部剩余年份（已存在的自动跳过）
rem 只跑某一年：在命令行里执行  启动Alpha158.bat --years 2008
chcp 65001 >nul
cd /d d:\量化投资课程\期末项目
D:\Anaconda3\envs\qlib_course\python.exe -u code\build_alpha158.py %*
pause
