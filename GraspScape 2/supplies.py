"""Small workshop supplies from the cabinet, with matching collision meshes."""

import numpy as np
import trimesh

from geometry import ObjectModel, loft

PREVIEW_SITES = 384


def cabinet_supplies():
    # Chamfered rectangular rubber with a flat base and a sloping bevel.
    outline = np.array([[23, 8], [20, 11], [-20, 11], [-23, 8],
                        [-23, -8], [-20, -11], [20, -11], [23, -8]])
    eraser = loft("Eraser", outline, [(0, .88, 0), (2, 1., 0), (13, 1., 0), (16, .86, 0)])
    # Six convex wedges tile the hexagonal ring, leaving the bore empty in MuJoCo.
    angle = np.arange(6) * np.pi / 3
    unit = np.column_stack((np.cos(angle), np.sin(angle)))
    rings = [np.column_stack((unit * radius, np.full(6, z)))
             for radius, z in ((.020, 0.), (.020, .016), (.008, 0.), (.008, .016))]
    verts = np.vstack(rings)
    faces, parts = [], []
    for k in range(6):
        j = (k + 1) % 6
        for a,b,c,d in ((k,j,j+6,k+6), (k+6,j+6,j+18,k+18),
                        (k+18,j+18,j+12,k+12), (k+12,j+12,j,k)):
            faces.extend(((a,b,c), (a,c,d)))
        parts.append(trimesh.convex.convex_hull(verts[[k,j,k+6,j+6,k+12,j+12,k+18,j+18]]))
    spacer = ObjectModel("Hex spacer", trimesh.Trimesh(vertices=verts, faces=faces), parts)
    return {obj.name: obj for obj in (eraser, spacer)}
