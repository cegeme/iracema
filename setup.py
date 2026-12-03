import codecs
import os.path

from setuptools import setup, find_packages

def read(rel_path):
    here = os.path.abspath(os.path.dirname(__file__))
    with codecs.open(os.path.join(here, rel_path), 'r') as fp:
        return fp.read()

def get_version(rel_path):
    for line in read(rel_path).splitlines():
        if line.startswith('__version__'):
            delim = '"' if '"' in line else "'"
            return line.split(delim)[1]
    else:
        raise RuntimeError("Unable to find version string.")

with open("README.rst", "r") as fh:
    long_description = fh.read()

setup(
    name='iracema',
    url='http://github.com/cegeme/iracema',
    version=get_version('iracema/__init__.py'),
    author='Tairone Magalhães',
    author_email='taironemagalhaes@gmail.com',
    description='[NO LONGER MAINTAINED] Audio Content Analysis for Research on Musical Expressiveness and Individuality',
    long_description=long_description,
    long_description_content_type='text/x-rst',
    install_requires=[
        'numpy>=1.18.5',
        'scipy>=1.6.1',
        'sounddevice>=0.3.12',
        'audioread>=2.1.8',
        'matplotlib==3.3.4',
        'resampy==0.2.2',
        'Deprecated==1.2.10',
        'librosa==0.8.0',
        'w3lib==1.22.0',
        'tensorflow==2.3.2'],
    classifiers=[
        'Development Status :: 7 - Inactive',
        'Intended Audience :: Developers',
        'Intended Audience :: Science/Research',
        'Programming Language :: Python :: 3',
        'License :: OSI Approved :: GNU General Public License v3 (GPLv3)',
        'Topic :: Multimedia :: Sound/Audio :: Analysis',
        'Topic :: Scientific/Engineering :: Information Analysis',
        'Topic :: Software Development :: Libraries',
    ],
    packages=find_packages(),
    include_package_data = True,
    package_data = {
        'iracema' : [
            'assets/audio/Click.wav',
            'segmentation/clari-onsets.h5'
        ],
    },
)
