"""Report mesh quality and morphology per generated particle, without repairing it."""
import argparse
import csv
from pathlib import Path

import numpy as np

from particle_core.metrics import describe, topology


def measure(folder, destination):
    mesh = np.load(folder / 're_coor.npy', mmap_mode='r')
    faces = np.load(folder / 'faces.npy')
    topo = topology(faces, mesh.shape[1])
    with destination.open('w', newline='', encoding='utf8') as out:
        for i, xyzr in enumerate(mesh):
            if not (xyzr[:,3]>0).all():
                raise ValueError(f"Invalid radius on mesh {i}")
            row = dict(id=i, **describe(xyzr[:,:3], faces, topo))
            if i == 0:
                writer = csv.DictWriter(out, fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, help='Directory with re_coor.npy and faces.npy')
    parser.add_argument('destination', type=Path, help='Output CSV file')
    args = parser.parse_args()
    measure(args.folder, args.destination)
