"""Reserva registros y limpia los mundos generados de los ensayos."""

from pathlib import Path
import re
from shutil import copyfile
from uuid import uuid4

from configuracion import PROYECTO


def limpiar_mundo_generado(ruta, *, ventana_abierta=False):
    """Elimina el mundo de esta corrida y sus archivos auxiliares."""
    mundo = Path(ruta)
    patron = r"ensayo_(libre|bloqueado|ciclico|recolectar|entrenar)_\d{8}_\d{6}_\d{6}\.wbt"
    if not re.fullmatch(patron, mundo.name) or mundo.parent.resolve() != (PROYECTO / "worlds").resolve():
        return
    for archivo in (mundo, mundo.with_name(f".{mundo.stem}.wbproj"), mundo.with_name(f".{mundo.stem}.jpg")):
        try:
            archivo.unlink(missing_ok=True)
        except PermissionError:
            # El lanzador vuelve a intentarlo después de que Webots cierre.
            if not ventana_abierta:
                raise


def reservar_salida(original):
    """Reserva una carpeta y protege las corridas previas."""
    original.mkdir(parents=True, exist_ok=True)
    archivos_preparados = {"ensayo.json", "webots.log"}
    if all(archivo.name in archivos_preparados for archivo in original.iterdir()):
        # Una sola ejecución puede reclamar la carpeta inicial.
        try:
            (original / ".iniciado").touch(exist_ok=False)
        except FileExistsError:
            pass
        else:
            return original

    # Reserva otro destino para cada repetición.
    while True:
        nueva = original.with_name(f"{original.name}_repeticion_{uuid4().hex[:12]}")
        try:
            nueva.mkdir()
        except FileExistsError:
            continue
        break
    metadatos = original / "ensayo.json"
    if metadatos.is_file():
        copyfile(metadatos, nueva / metadatos.name)
    return nueva
