from setuptools import setup, find_packages

setup(
    name='inertial_mode',
    version='0.1',
    package_dir={'': 'src'},
    packages=find_packages(where='src'),
    install_requires=[
        'numpy>=2.3',
        'scipy>=1.16',
        'matplotlib>=3.10',
        'shtns==3.7.3',
        'cartopy>=0.24',
        'pandas>=2.3',
        'astropy>=7.1',
        ],
    python_requires='>=3.13',
    author='Mandowara'
)
