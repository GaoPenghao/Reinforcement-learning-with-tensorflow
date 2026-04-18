1. env
conda create -n tf1_dqn python=3.7
conda activate tf1_dqn
conda install tensorflow-gpu=1.15 cudatoolkit=10.0 cudnn=7.6
pip install gymnasium==0.26.3 pandas==1.3.5
# test env
python -c "import tensorflow as tf; print(tf.__version__); print('GPU:', tf.test.is_gpu_available())"
conda install matplotlib
pip install "gymnasium[classic_control]"