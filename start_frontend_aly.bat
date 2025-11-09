@echo off
echo 🚀 Starting ASSISTANT_ALY Frontend (static)
echo 📍 http://localhost:5173
echo --------------------------------------------------

echo 🌐 Launching Node static server for ASSISTANT_ALY\www...
npx --yes http-server ASSISTANT_ALY\www -p 5173 -c-1

pause

