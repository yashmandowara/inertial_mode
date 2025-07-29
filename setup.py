from setuptools import setup, find_packages

setup(
    name='inertial_mode',
    version='0.1',
    package_dir={'': 'src'},
    packages=find_packages(where='src'),
    install_requires=[
        'numpy',
        'scipy',
        'matplotlib',
        'shtns==3.7.3',
        'cartopy',
        'pandas',
        'astropy',
        ],
    author='Mandowara'
)
