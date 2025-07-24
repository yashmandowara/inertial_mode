from setuptools import setup, find_packages

setup(
    name='inertial_mode',
    version='0.1',
    package_dir={'': 'src'},
    packages=find_packages(where='src'),
    python_requires='>=3.9, <3.10',
    install_requires=[
        'numpy',
        'scipy',
        'matplotlib',
        'shtns',
        'cartopy',
        'pandas',
        'astropy',
        ],
    author='Mandowara'
)
