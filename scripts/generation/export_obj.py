"""Export the saved mesh batch as individually numbered Wavefront OBJ files in a ZIP."""
import argparse
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np


def export_meshes(folder, destination):
    meshes = np.load(folder/'re_coor.npy', mmap_mode='r')
    faces = np.load(folder/'faces.npy')
    if meshes.ndim != 3 or meshes.shape[2] != 4 or faces.min() < 0 or faces.max() >= meshes.shape[1]:
        raise ValueError("Invalid mesh arrays or face indices")
    # All particles have the same connectivity.
    topology = io.BytesIO()
    np.savetxt(topology, faces+1, fmt='f %d %d %d')
    triangles = topology.getvalue()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        path = Path(tmp)/'output.zip'
        with ZipFile(path, 'w', compression=ZIP_DEFLATED, compresslevel=1) as archive:
            for i, mesh in enumerate(meshes):
                if not np.isfinite(mesh).all() or mesh[:, 3].min() <= 0:
                    raise ValueError(f"Invalid coordinates at particle {i}")
                stream = io.BytesIO()
                stream.write(f'# Dimensionless shape, sample {i}\no particle_{i:03d}\n'.encode())
                np.savetxt(stream, mesh[:, :3], fmt='v %.9g %.9g %.9g')
                stream.write(triangles)
                archive.writestr(f'particle_{i:03d}.obj',stream.getvalue())
        path.replace(destination)
    print(f"Exported {len(meshes)} meshes to {destination}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, help='Directory with re_coor.npy and faces.npy')
    parser.add_argument('destination', type=Path, help='Destination ZIP archive')
    args = parser.parse_args()
    export_meshes(args.folder, args.destination)
