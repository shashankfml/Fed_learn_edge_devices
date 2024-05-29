import psutil
from datetime import datetime
import pandas as pd
import time
import os
import sys
import argparse
# start = time.time()
def get_processes_info():
	# the list the contain all process dictionaries
	processes = []
	
	for process in psutil.process_iter():
		try:
			with process.oneshot():
				pid = process.pid
				
				if pid == 0:
					continue
				name = process.name()
				
				try:
					create_time = process.create_time()
					# create_time = datetime.fromtimestamp(process.create_time())
				
				except OSError:
					create_time = psutil.boot_time()
					# create_time = datetime.fromtimestamp(psutil.boot_time())
					
				try:
					cores = len(process.cpu_affinity())
				
				except psutil.AccessDenied:
						cores = 0
					
				cpu_usage = process.cpu_percent()

				try:
					# get the process priority (a lower value means a more prioritized process)
					nice = int(process.nice())
					
				except psutil.AccessDenied:
					nice = 0
					
				try:
					# get the memory usage in bytes
					memory_usage = process.memory_full_info().uss
					# print(memory_usage)
					
				except psutil.AccessDenied:
					memory_usage = 0
					

				status = process.status()

				# get the number of total threads spawned by this process
				n_threads = process.num_threads()
				

				# get the username of user spawned the process
				try:
					username = process.username()
				except psutil.AccessDenied:
					username = "N/A"
		except psutil.NoSuchProcess:
			continue
		except psutil.ZombieProcess:
			continue
				
		processes.append({
			'pid': pid, 'name': name, 'create_time': create_time,
			'cores': cores, 'cpu_usage': cpu_usage, 'status': status, 'nice': nice,
			'memory_usage': memory_usage, 'username': username,
		})
		
		dataframe = construct_dataframe(processes)
		names = dataframe['name'].values.tolist()
		

		names = list(set(names))



	return set(names[:3])


def construct_dataframe(processes):
	# convert to pandas dataframe
	df = pd.DataFrame.from_dict(processes)
	df_ = df[df['username'] != 'root'].copy()

	df_.sort_values("memory_usage", inplace=True, ascending=False)
	

	return df_




def main(pid,old_processes):
	check_proc = ""
	while True:
		new_processes = get_processes_info()
		print(old_processes)
		print(new_processes)

		try:
			z = new_processes.difference(old_processes)
			print(z)

			
			if len(z)>0:
				print("Pausing")
				psutil.Process(pid=int(pid)).suspend()
				print(z)


			else:
				print("Resuming")
				psutil.Process(pid=int(pid)).resume()
		except:
			print("Process completed")
			sys.exit()

		time.sleep(20)





if __name__=="__main__":

	processes = get_processes_info()
	

	with open("pid.txt","r") as f:
		pid = f.read()

	main(pid,processes)
