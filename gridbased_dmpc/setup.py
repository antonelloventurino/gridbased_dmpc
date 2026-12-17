from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'gridbased_dmpc'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        #('share/' + package_name + '/models', glob('models/*')),
        ('share/' + package_name + '/worlds', ['worlds/industry.world']),
        (os.path.join('share', package_name, 'launch'), glob(os.path.join('launch', '*launch.[pxy][yma]*')))
    ],
    install_requires=[
        'setuptools',
        'numpy',
        'cvxpy',
        'scipy',
    ],
    zip_safe=True,
    maintainer='Antonello Venturino',
    maintainer_email='posta@antonelloventurino.me',
    description='A grid-based distributed MPC planner for multi-robot systems',
    license='BSD-3-Clause',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'local_planner = gridbased_dmpc.local_planner:main',
            'global_planner = gridbased_dmpc.global_planner:main',
            'fake_scheduler = gridbased_dmpc.fake_scheduler:main',
            'offline_set_computation = gridbased_dmpc.offline_set_computation:main',
            'local_gb_mpc = gridbased_dmpc.local_gb_mpc:main',
        ],
    },
)
