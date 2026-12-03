"""Crawler académico de JKAnime: título, sinopsis y géneros a CSV.

Ejemplo: python crawler.py --url https://jkanime.net/ --limite 500
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import re
import time
from collections import deque
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup


BASE = "https://jkanime.net"
AGENTE = "FundamentosIA-Crawler/1.0 (proyecto academico; solo metadatos)"
COLUMNAS = ("titulo", "resumen", "genero")
LOG = logging.getLogger("crawler")


class ErrorCrawler(Exception):
    """Error recuperable de una página o de su estructura."""


class DetenerCrawler(ErrorCrawler):
    """Condición que impide continuar haciendo peticiones."""


def normalizar_url(url: str, base: str = BASE) -> str:
    """Acepta únicamente HTTPS del dominio elegido y elimina fragmentos."""
    parsed = urlsplit(urljoin(base, url.strip()))
    if (parsed.scheme not in ("http", "https")
            or parsed.hostname not in {"jkanime.net", "www.jkanime.net"}
            or parsed.username or parsed.password or parsed.port not in (None, 80, 443)):
        raise ValueError("La URL debe pertenecer a https://jkanime.net/.")
    path = re.sub(r"/+", "/", parsed.path) or "/"
    query = urlencode(sorted(parse_qsl(parsed.query, keep_blank_values=True)))
    return urlunsplit(("https", "jkanime.net", path, query, ""))


def url_inicial(url: str) -> str:
    if not url.strip():
        url = BASE
    if "://" not in url:
        url = "https://" + url
    url = normalizar_url(url)
    path = urlsplit(url).path
    if path == "/":
        return BASE + "/directorio"
    if path.rstrip("/") == "/directorio":
        return url
    if not re.fullmatch(r"/[a-z0-9-]+/?", path) or path.strip("/") in {
        "buscar", "horario", "pedidos", "top", "comunidad", "aleatorio", "guardado",
        "historial", "estrenos", "notificaciones", "app", "ajax_search",
    }:
        raise ValueError("Introduce la portada, el directorio o la ficha de un anime.")
    return BASE + path.rstrip("/") + "/"


def es_directorio(url: str) -> bool:
    return urlsplit(url).path.rstrip("/") == "/directorio"


def texto_limpio(texto: str) -> str:
    return " ".join(texto.split())


def leer_directorio(html: str, url: str) -> tuple[list[str], str | None]:
    """Lee JSON incrustado; no ejecuta JavaScript ni usa eval()."""
    soup = BeautifulSoup(html, "html.parser")
    catalogo = None
    for script in soup.find_all("script"):
        contenido = script.string or script.get_text()
        match = re.search(r"\b(?:var|let|const)\s+animes\s*=\s*", contenido)
        if match:
            try:
                catalogo, _ = json.JSONDecoder().raw_decode(contenido[match.end():])
            except json.JSONDecodeError as exc:
                raise ErrorCrawler("El JSON del directorio no es válido.") from exc
            break
    if not isinstance(catalogo, dict) or not isinstance(catalogo.get("data"), list):
        raise ErrorCrawler("No se encontró el catálogo JSON; revisa la estructura del sitio.")
    urls = []
    for anime in catalogo["data"]:
        if not isinstance(anime, dict):
            continue
        enlace = anime.get("url")
        if not enlace and anime.get("slug"):
            enlace = f"/{anime['slug']}/"
        if enlace:
            try:
                ficha = normalizar_url(enlace, url)
                if re.fullmatch(r"/[a-z0-9-]+/", urlsplit(ficha).path):
                    urls.append(ficha)
            except ValueError:
                continue
    siguiente = catalogo.get("next_page_url")
    if siguiente:
        try:
            siguiente = normalizar_url(siguiente, url)
            if not es_directorio(siguiente):
                siguiente = None
        except ValueError:
            siguiente = None
    return list(dict.fromkeys(urls)), siguiente


def leer_ficha(html: str) -> dict[str, str]:
    soup = BeautifulSoup(html, "html.parser")
    titulo = soup.select_one(".anime_info h3")
    resumen = soup.select_one(".anime_info p.scroll")
    # El sitio repite la información en las vistas de escritorio y móvil.
    generos = []
    for li in soup.find_all("li"):
        etiqueta = li.find("span", recursive=False)
        if etiqueta and re.fullmatch(r"g[eé]neros?\s*:", etiqueta.get_text(strip=True), re.I):
            generos = [texto_limpio(a.get_text(" ", strip=True)) for a in li.find_all("a")]
            break
    fila = {
        "titulo": texto_limpio(titulo.get_text(" ", strip=True)) if titulo else "",
        "resumen": texto_limpio(resumen.get_text(" ", strip=True)) if resumen else "",
        "genero": " | ".join(dict.fromkeys(g for g in generos if g)),
    }
    faltantes = [campo for campo, valor in fila.items() if not valor]
    if faltantes:
        raise ErrorCrawler("Ficha incompleta; faltan: " + ", ".join(faltantes))
    return fila


class ClienteWeb:
    """Sesión secuencial con robots.txt, pausas, timeout y reintentos."""

    def __init__(self, pausa=1.0, timeout=30.0, reintentos=2, max_peticiones=None):
        self.pausa = pausa
        self.timeout = timeout
        self.reintentos = reintentos
        self.max_peticiones = max_peticiones
        self.peticiones = 0
        self.ultima_peticion = 0.0
        self.robots = None
        self.sesion = requests.Session()
        self.sesion.headers.update({"User-Agent": AGENTE, "Accept-Language": "es"})

    def _peticion(self, url: str) -> requests.Response:
        for redireccion in range(6):
            url = normalizar_url(url)
            if self.robots and not self.robots.can_fetch(AGENTE, url):
                raise ErrorCrawler("robots.txt no permite visitar esta URL.")
            if self.max_peticiones is not None and self.peticiones >= self.max_peticiones:
                raise DetenerCrawler("Se alcanzó el máximo de peticiones HTTP de esta ejecución.")
            time.sleep(max(0, self.pausa - (time.monotonic() - self.ultima_peticion)))
            self.ultima_peticion = time.monotonic()
            self.peticiones += 1
            respuesta = self.sesion.get(url, timeout=self.timeout, allow_redirects=False)
            if respuesta.status_code not in {301, 302, 303, 307, 308}:
                return respuesta
            destino = respuesta.headers.get("Location")
            respuesta.close()
            if not destino:
                raise ErrorCrawler("Redirección sin destino.")
            try:
                url = normalizar_url(destino, url)
            except ValueError as exc:
                raise ErrorCrawler("Redirección fuera del dominio permitido.") from exc
        raise ErrorCrawler("Demasiadas redirecciones.")

    @staticmethod
    def _espera_reintento(respuesta, intento: int) -> float:
        espera = 2.0 ** (intento + 1)
        valor = respuesta.headers.get("Retry-After") if respuesta is not None else None
        if valor:
            try:
                espera = max(espera, float(valor))
            except ValueError:
                try:
                    fecha = parsedate_to_datetime(valor)
                    espera = max(espera, (fecha - datetime.now(timezone.utc)).total_seconds())
                except (TypeError, ValueError, OverflowError):
                    pass
        if not math.isfinite(espera) or espera > 60:
            raise DetenerCrawler("El servidor pide esperar más de un minuto; reanuda después.")
        return espera

    def _descargar(self, url: str, robots=False) -> str:
        for intento in range(self.reintentos + 1):
            respuesta = None
            try:
                respuesta = self._peticion(url)
                codigo = respuesta.status_code
                if robots and codigo in {404, 410}:
                    return "User-agent: *\nDisallow:\n"
                if codigo in {401, 403}:
                    raise DetenerCrawler(f"Acceso rechazado (HTTP {codigo}). No se continuará.")
                if codigo == 429 or 500 <= codigo <= 599:
                    if intento == self.reintentos:
                        if codigo == 429 or robots:
                            raise DetenerCrawler(f"El servidor sigue sin aceptar la consulta (HTTP {codigo}).")
                        raise ErrorCrawler(f"HTTP {codigo} después de los reintentos.")
                    espera = self._espera_reintento(respuesta, intento)
                    LOG.warning("HTTP %s; reintento en %.1f s.", codigo, espera)
                    time.sleep(espera)
                    continue
                respuesta.raise_for_status()
                # JKAnime declara UTF-8 en HTML; Requests puede asumir ISO-8859-1.
                return respuesta.content.decode("utf-8-sig")
            except requests.RequestException as exc:
                if respuesta is not None and respuesta.status_code < 500:
                    raise ErrorCrawler(f"HTTP {respuesta.status_code} en {url}") from exc
                if intento == self.reintentos:
                    raise ErrorCrawler(f"Error de conexión en {url}: {exc}") from exc
                time.sleep(self._espera_reintento(respuesta, intento))
            finally:
                if respuesta is not None:
                    respuesta.close()
        raise ErrorCrawler("No se pudo descargar la página.")

    def cargar_robots(self):
        texto = self._descargar(BASE + "/robots.txt", robots=True)
        self.robots = RobotFileParser()
        self.robots.parse(texto.splitlines())
        espera = self.robots.crawl_delay(AGENTE)
        frecuencia = self.robots.request_rate(AGENTE)
        if espera is not None:
            self.pausa = max(self.pausa, espera)
        if frecuencia and frecuencia.requests > 0:
            self.pausa = max(self.pausa, frecuencia.seconds / frecuencia.requests)
        if self.pausa > 60:
            raise DetenerCrawler("robots.txt requiere una pausa superior a un minuto.")

    def descargar(self, url):
        if self.robots is None:
            raise DetenerCrawler("Primero debe consultarse robots.txt.")
        return self._descargar(url)

    def cerrar(self):
        self.sesion.close()


def escribir_json(ruta: Path, datos):
    temporal = ruta.with_name(ruta.name + ".tmp")
    temporal.write_text(json.dumps(datos, ensure_ascii=False, indent=2), encoding="utf-8")
    temporal.replace(ruta)


def guardar(salida: Path, estado: dict):
    """El estado es la fuente de verdad; el CSV se puede reconstruir al reanudar."""
    salida.parent.mkdir(parents=True, exist_ok=True)
    escribir_json(salida.with_suffix(".estado.json"), estado)
    temporal = salida.with_name(salida.name + ".tmp")
    # BOM para que Excel en Windows reconozca acentos y eñes.
    with temporal.open("w", encoding="utf-8-sig", newline="") as archivo:
        writer = csv.DictWriter(archivo, fieldnames=COLUMNAS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(estado["registros"])
    temporal.replace(salida)


def cargar_estado(salida: Path, inicio: str) -> dict:
    ruta = salida.with_suffix(".estado.json")
    if ruta.exists():
        estado = json.loads(ruta.read_text(encoding="utf-8"))
        if estado.get("version") != 1 or estado.get("url_inicio") != inicio:
            raise ValueError("El estado pertenece a otra URL o versión; usa otra ruta --salida.")
        return estado
    if salida.exists():
        raise ValueError("El CSV ya existe sin su estado. Usa otra ruta --salida para conservarlo.")
    pendientes = [inicio] if es_directorio(inicio) else [inicio, BASE + "/directorio"]
    return {"version": 1, "url_inicio": inicio, "pendientes": pendientes,
            "visitadas": [], "registros": [], "errores": [], "peticiones_totales": 0}


def ejecutar(inicio: str, limite: int, salida: Path, cliente: ClienteWeb) -> dict:
    estado = cargar_estado(salida, inicio)
    if len(estado["registros"]) > limite:
        raise ValueError("El CSV ya tiene más registros que el límite; usa otra ruta --salida.")
    pendientes = deque(estado["pendientes"])
    conocidas = set(estado["visitadas"]) | set(pendientes)
    completadas = {fila["url"] for fila in estado["registros"]}
    peticiones_previas = estado["peticiones_totales"]
    inicio_tiempo = time.monotonic()
    motivo = "objetivo_alcanzado"
    consecutivos = 0
    try:
        if len(estado["registros"]) < limite:
            cliente.cargar_robots()
        while pendientes and len(estado["registros"]) < limite:
            url = pendientes[0]  # Se retira solo después de procesarla.
            # Una interrupción puede llegar entre añadir una fila y retirar su URL.
            if url in completadas:
                pendientes.popleft()
                if url not in estado["visitadas"]:
                    estado["visitadas"].append(url)
                continue
            try:
                html = cliente.descargar(url)
                if es_directorio(url):
                    fichas, siguiente = leer_directorio(html, url)
                    nuevos = [u for u in fichas if u not in conocidas]
                    pendientes.extend(nuevos)
                    conocidas.update(nuevos)
                    if siguiente and siguiente not in conocidas:
                        pendientes.append(siguiente)
                        conocidas.add(siguiente)
                    LOG.info("Directorio: %s fichas nuevas.", len(nuevos))
                else:
                    fila = leer_ficha(html)
                    fila["url"] = url  # Trazabilidad en el estado; CSV con solo tres columnas.
                    estado["registros"].append(fila)
                    completadas.add(url)
                    LOG.info("[%s/%s] %s", len(estado["registros"]), limite, fila["titulo"])
                consecutivos = 0
            except DetenerCrawler:
                raise
            except ErrorCrawler as exc:
                estado["errores"].append({"url": url, "error": str(exc)})
                LOG.warning("Se omite %s: %s", url, exc)
                consecutivos += 1
                # Si cambió el catálogo no se puede continuar con la paginación.
                if es_directorio(url) or consecutivos >= 5:
                    raise DetenerCrawler("Se detuvo por errores consecutivos o un directorio ilegible.") from exc
            pendientes.popleft()
            estado["visitadas"].append(url)
            estado["pendientes"] = list(pendientes)
            estado["peticiones_totales"] = peticiones_previas + cliente.peticiones
            guardar(salida, estado)
        if len(estado["registros"]) < limite:
            motivo = "catalogo_agotado"
    except KeyboardInterrupt:
        motivo = "interrumpido"
        LOG.info("Interrupción recibida; guardando el avance.")
    except DetenerCrawler as exc:
        motivo = str(exc)
        LOG.warning("%s", exc)
    except ErrorCrawler as exc:
        motivo = str(exc)
        LOG.error("%s", exc)
    finally:
        estado["pendientes"] = list(pendientes)
        estado["peticiones_totales"] = peticiones_previas + cliente.peticiones
        guardar(salida, estado)
        cliente.cerrar()
    reporte = {
        "url_inicio": inicio, "limite": limite, "registros": len(estado["registros"]),
        "completo": len(estado["registros"]) >= limite, "motivo": motivo,
        "peticiones_ejecucion": cliente.peticiones,
        "peticiones_totales": estado["peticiones_totales"],
        "errores_acumulados": len(estado["errores"]), "pendientes": len(pendientes),
        "duracion_segundos": round(time.monotonic() - inicio_tiempo, 2),
        "fecha_utc": datetime.now(timezone.utc).isoformat(), "csv": str(salida.resolve()),
    }
    escribir_json(salida.with_suffix(".reporte.json"), reporte)
    return reporte


def entero_positivo(valor):
    numero = int(valor)
    if numero < 1:
        raise argparse.ArgumentTypeError("Debe ser un entero positivo.")
    return numero


def numero_positivo(valor):
    numero = float(valor)
    if not math.isfinite(numero) or numero <= 0:
        raise argparse.ArgumentTypeError("Debe ser un número positivo y finito.")
    return numero


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", help="URL de portada, directorio o ficha; se pregunta si se omite.")
    parser.add_argument("--limite", type=entero_positivo, default=500,
                        help="Número objetivo de registros completos (1–1000; predeterminado: 500).")
    parser.add_argument("--salida", type=Path, default=Path("datos/animes.csv"))
    parser.add_argument("--pausa", type=numero_positivo, default=1.0,
                        help="Segundos mínimos entre peticiones (al menos 1).")
    parser.add_argument("--timeout", type=numero_positivo, default=30.0)
    parser.add_argument("--reintentos", type=int, choices=range(0, 6), default=2)
    parser.add_argument("--max-peticiones", type=entero_positivo,
                        help="Tope HTTP por ejecución, incluyendo robots.txt, reintentos y directorios.")
    args = parser.parse_args(argv)
    if args.limite > 1000 or args.pausa < 1:
        parser.error("--limite debe ser de 1 a 1000 y --pausa debe ser al menos 1 segundo.")
    if args.salida.suffix.lower() != ".csv":
        parser.error("--salida debe terminar en .csv.")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")
    try:
        entrada = args.url if args.url is not None else input("URL inicial [https://jkanime.net/]: ")
        inicio = url_inicial(entrada)
        cliente = ClienteWeb(args.pausa, args.timeout, args.reintentos, args.max_peticiones)
        reporte = ejecutar(inicio, args.limite, args.salida, cliente)
    except (ValueError, OSError, EOFError) as exc:
        LOG.error("%s", exc)
        return 1
    print(f"\nRegistros completos: {reporte['registros']}/{args.limite}")
    print(f"Peticiones HTTP de esta ejecución: {reporte['peticiones_ejecucion']}")
    print(f"CSV: {reporte['csv']}")
    if not reporte["completo"]:
        print("El objetivo está pendiente. Repite el comando para reanudar el avance guardado.")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
