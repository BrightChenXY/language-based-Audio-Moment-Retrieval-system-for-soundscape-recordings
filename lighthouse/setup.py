from setuptools import setup, find_packages

setup(
    name='lighthouse',
    version='0.1',
    install_requires=['easydict', 'pandas', 'tqdm', 'pyyaml', 'scikit-learn', 'ffmpeg-python',
                      'ftfy', 'regex', 'einops', 'fvcore', 'gradio', 'torchlibrosa', 'librosa',
                      'msclap', 'torch-audiomentations', 'transformers<=4.51.3', 'numpy<=1.23.5', 'tensorboard',
                      'clip@git+https://github.com/openai/CLIP.git'],
    packages=find_packages(exclude=['training']),
)
