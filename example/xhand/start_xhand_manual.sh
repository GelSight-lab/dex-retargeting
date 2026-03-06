#!/bin/bash

# 1. Stop existing processes to avoid port conflicts
echo "Cleaning up old processes..."
sudo pkill -9 hand_main
sudo /usr/local/redis7.4/bin/redis-cli shutdown 2>/dev/null

# 2. Fix system settings
echo "--- 1. Fixing system settings ---"
sudo sysctl vm.overcommit_memory=1
sudo sysctl -w net.core.somaxconn=1024

# 3. Start Redis
echo "--- 2. Starting Redis ---"
sudo /usr/local/redis7.4/bin/redis-server --daemonize yes
sleep 2
# Prevent Redis from blocking writes if it can't save to disk (crucial for permissions)
sudo /usr/local/redis7.4/bin/redis-cli config set stop-writes-on-bgsave-error no

# 4. Start IoTDB
echo "--- 3. Starting IoTDB ---"
sudo /usr/local/apache-iotdb-1.3.0-all-bin/sbin/start-standalone.sh
echo "Waiting 3 seconds for IoTDB to initialize fully..."
sleep 3

# 5. Launch UI and App
echo "--- 4. Starting XHAND Application ---"
# Open browser in the background after a 5-second delay
(sleep 5 && xdg-open http://127.0.0.1:1888) &

# Start the main application in the foreground
sudo /usr/local/xhand/hand_main
