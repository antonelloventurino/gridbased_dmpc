import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'gridbased_dmpc'


def tree(folder):
    """List (install folder, files) for every subfolder of folder."""
    entries = []
    for root, _, files in os.walk(folder):
        if files:
            entries.append((os.path.join('share', package_name, root), [os.path.join(root, f) for f in files]))
    return entries


setup(
    name=package_name,
    version='2.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*')),
        (os.path.join('share', package_name, 'maps'), glob('maps/*')),
        (os.path.join('share', package_name, 'rviz'), glob('rviz/*')),
        (os.path.join('share', package_name, 'worlds'), glob('worlds/*')),
    ] + tree('models'),
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Antonello Venturino',
    maintainer_email='posta@antonelloventurino.me',
    description='A ROS 2 and Gazebo simulation package for distributed control of TurtleBot3 robots '
                'in industrial environments.',
    license='BSD-3-Clause',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'global_planner = gridbased_dmpc.global_planner:main',
            'local_planner = gridbased_dmpc.local_planner:main',
            'local_gb_mpc = gridbased_dmpc.local_gb_mpc:main',
            'offline_set_computation = gridbased_dmpc.offline_set_computation:main',
            'fake_scheduler = gridbased_dmpc.fake_scheduler:main',
        ],
    },
)
