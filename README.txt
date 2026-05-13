To run the following programs first follow these steps
**Make sure to have python 3 installed on a 64-bit linux system**
**Make sure to have git and git-lfs packages installed as well**

1. Run make install to install a python virtual enviroment and packages

2. Run the following command in the prohject directory to swtich to the virtual enviroment
   source .venv/bin/activate

3. Select from the following to run a program

    yolo_cloud_pb2_grpc.py (ignore, dep for server program)
    yolo_cloud_pb2.py (ignore, dep for server program)

    YOLO.py:
        python3 YOLO.py

    YOLO_Window_Local.py:
        Must be run with the following command line arguements
        
        python3 YOLO_Window_Local.py <Window Size>

        <Window Size> must be replaced by a valid number

    YOLO_Window_Client.py && YOLO_Window_Server.py:
        YOLO_Window_Server must be run first, up to 5 instances in separate shells can be run with different ports
        YOLO_Window_Server servers must be run on the same machine, client only targets 1 IP address
        Must be run with the following command line arguements
        
        python3 YOLO_Window_Server.py <Port>

        <Port> must be replaced by a valid port number

        Then client can be run, only one instance of client should be run
        
        python3 YOLO_Window_Client.py <Window Size> <IP addr> <Port #1> <Port #2> <Port #3> <Port #4> <Port #5>

        <Window Size> must be replaced by a valid number
        <IP addr> must be replaced by a ip address of the form x.x.x.x where x is a number 0-255

        The following command line arguements for ports are optional 
        <Port #1> must be replaced by a valid port number
        <Port #2> must be replaced by a valid port number
        <Port #3> must be replaced by a valid port number
        <Port #4> must be replaced by a valid port number
        <Port #5> must be replaced by a valid port number

        If no ports are entered default ports are as follows
        port 1 = 50051
        port 2 = 50052
        port 3 = 50053
        port 4 = 50054
        port 5 = 50055

        
