#!/usr/bin/env python3
import numpy as np

def rot_z(yaw):
    """
    Crea una matrice di rotazione 2D per una rotazione attorno all'asse Z.
    
    :param yaw: Angolo di rotazione in radianti.
    :return: Matrice di rotazione 2x2.
    """
    return np.array([
        [np.cos(yaw), -np.sin(yaw)],
        [np.sin(yaw), np.cos(yaw)]
    ])

def quaternion_to_yaw(q):
    """
    Converte un quaternion in un angolo di yaw (rotazione attorno all'asse Z).
    
    :param q: Quaternion (con componenti x, y, z, w).
    :return: Angolo di yaw in radianti.
    """
    return np.arctan2(
        2 * (q.w * q.z + q.x * q.y),
        1 - 2 * (q.y ** 2 + q.z ** 2)
    )

