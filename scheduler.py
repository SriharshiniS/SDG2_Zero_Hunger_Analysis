import schedule
import time
import os

def monitor():
    os.system("python monitor.py")

def retrain():
    os.system("python retrain.py")

schedule.every().day.do(monitor)
schedule.every().sunday.do(retrain)

print("⏱️ Scheduler started...")

while True:
    schedule.run_pending()
    time.sleep(60)