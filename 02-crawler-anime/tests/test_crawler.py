"""Pruebas sin Internet: extracción, límites HTTP, errores y reanudación."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import requests

from crawler import (
    BASE, ClienteWeb, DetenerCrawler, ErrorCrawler, cargar_estado, ejecutar, guardar,
    leer_directorio, leer_ficha, normalizar_url, url_inicial,
)


def ficha(titulo="Anime de prueba"):
    return f'''<html><div class="anime_info"><h3>{titulo}</h3>
        <p class="scroll">Una aventura, con "amistad".<br> Segunda línea y acción.</p></div>
        <ul><li><span>Generos:</span><a href="/genero/accion/">Acción</a>,
        <a href="/genero/comedia/">Comedia</a><a>Acción</a></li></ul>
        <li><span>Generos:</span><a>Acción</a></li></html>'''


def directorio(slugs, siguiente=None):
    datos = {"data": [{"slug": s} for s in slugs], "next_page_url": siguiente}
    return "<script>var animes = " + json.dumps(datos) + ";</script>"


def respuesta(codigo=200, contenido="", headers=None):
    resultado = requests.Response()
    resultado.status_code = codigo
    resultado._content = contenido.encode("utf-8")
    resultado._content_consumed = True
    resultado.headers.update(headers or {})
    resultado.url = BASE
    return resultado


class ClienteFalso:
    def __init__(self, paginas, interrumpir=None, presupuesto=None):
        self.paginas = paginas
        self.interrumpir = interrumpir
        self.presupuesto = presupuesto
        self.peticiones = 0
        self.consultadas = []
        self.cerrado = False

    def cargar_robots(self):
        self.peticiones += 1

    def descargar(self, url):
        if self.presupuesto is not None and self.peticiones >= self.presupuesto:
            raise DetenerCrawler("Presupuesto agotado")
        self.peticiones += 1
        self.consultadas.append(url)
        if url == self.interrumpir:
            raise KeyboardInterrupt
        valor = self.paginas[url]
        if isinstance(valor, Exception):
            raise valor
        return valor

    def cerrar(self):
        self.cerrado = True


class ExtraccionTests(unittest.TestCase):
    def test_resumen_completo_acentos_y_generos_sin_duplicados(self):
        datos = leer_ficha(ficha("Título ñ"))
        self.assertEqual(datos["titulo"], "Título ñ")
        self.assertEqual(datos["genero"], "Acción | Comedia")
        self.assertEqual(datos["resumen"], 'Una aventura, con "amistad". Segunda línea y acción.')

    def test_rechaza_ficha_incompleta_sin_inventar_datos(self):
        with self.assertRaisesRegex(ErrorCrawler, "genero"):
            leer_ficha('<div class="anime_info"><h3>A</h3><p class="scroll">B</p></div>')

    def test_no_usa_descripcion_seo_truncada(self):
        with self.assertRaisesRegex(ErrorCrawler, "resumen"):
            leer_ficha('<meta name="description" content="Texto truncado...">')

    def test_paginacion_json_y_deduplicacion(self):
        urls, siguiente = leer_directorio(directorio(["uno", "uno", "dos"], "/directorio?p=2"), BASE)
        self.assertEqual(urls, [BASE + "/uno/", BASE + "/dos/"])
        self.assertEqual(siguiente, BASE + "/directorio?p=2")

    def test_descarta_dominios_externos_y_no_ejecuta_javascript(self):
        html = '<script>var animes = {"data":[{"url":"https://otro.test/uno/"}],'
        html += '"next_page_url":"https://otro.test/"}; throw new Error("no ejecutar");</script>'
        self.assertEqual(leer_directorio(html, BASE), ([], None))

    def test_detecta_catalogo_ausente_o_json_roto(self):
        for html in ["<p>Sin catálogo</p>", "<script>var animes = {invalido};</script>"]:
            with self.subTest(html=html), self.assertRaises(ErrorCrawler):
                leer_directorio(html, BASE)

    def test_url_inicial_y_normalizacion(self):
        self.assertEqual(url_inicial("jkanime.net"), BASE + "/directorio")
        self.assertEqual(url_inicial("https://www.jkanime.net/uno/?track=1#x"), BASE + "/uno/")
        self.assertEqual(normalizar_url("/directorio?p=2#x"), BASE + "/directorio?p=2")

    def test_rechaza_sitios_externos_credenciales_y_episodios(self):
        for url in ["https://otro.test/", "https://jkanime.net.otro.test/", "https://u:p@jkanime.net/",
                    "https://jkanime.net:8080/", "https://jkanime.net/uno/1/", "https://jkanime.net/horario"]:
            with self.subTest(url=url), self.assertRaises(ValueError):
                url_inicial(url)


@patch("crawler.time.sleep")
class ClienteTests(unittest.TestCase):
    def test_presupuesto_cuenta_robots_y_detiene_antes_de_la_siguiente_peticion(self, sleep):
        cliente = ClienteWeb(max_peticiones=1)
        cliente.sesion.get = Mock(return_value=respuesta(contenido="User-agent: *\nDisallow:"))
        cliente.cargar_robots()
        with self.assertRaises(DetenerCrawler):
            cliente.descargar(BASE + "/uno/")
        self.assertEqual(cliente.peticiones, 1)
        self.assertEqual(cliente.sesion.get.call_count, 1)
        cliente.cerrar()

    def test_respeta_robots_y_su_pausa(self, sleep):
        cliente = ClienteWeb()
        cliente.sesion.get = Mock(return_value=respuesta(
            contenido="User-agent: *\nDisallow: /privado/\nCrawl-delay: 3"))
        cliente.cargar_robots()
        self.assertEqual(cliente.pausa, 3)
        with self.assertRaisesRegex(ErrorCrawler, "robots.txt"):
            cliente.descargar(BASE + "/privado/")
        self.assertEqual(cliente.peticiones, 1)
        cliente.cerrar()

    def test_reintenta_503_y_conserva_utf8(self, sleep):
        cliente = ClienteWeb()
        cliente.sesion.get = Mock(side_effect=[respuesta(503), respuesta(contenido="Sinopsis ñ acción")])
        self.assertEqual(cliente._descargar(BASE), "Sinopsis ñ acción")
        self.assertEqual(cliente.peticiones, 2)
        cliente.cerrar()

    def test_403_no_se_intenta_eludir(self, sleep):
        cliente = ClienteWeb()
        cliente.sesion.get = Mock(return_value=respuesta(403))
        with self.assertRaises(DetenerCrawler):
            cliente._descargar(BASE)
        self.assertEqual(cliente.peticiones, 1)
        cliente.cerrar()

    def test_429_respeta_retry_after_sin_espera_bloqueante_larga(self, sleep):
        cliente = ClienteWeb()
        cliente.sesion.get = Mock(return_value=respuesta(429, headers={"Retry-After": "120"}))
        with self.assertRaises(DetenerCrawler):
            cliente._descargar(BASE)
        self.assertEqual(cliente.peticiones, 1)
        cliente.cerrar()

    def test_redireccion_externa_no_se_sigue(self, sleep):
        cliente = ClienteWeb()
        cliente.sesion.get = Mock(return_value=respuesta(302, headers={"Location": "https://otro.test/"}))
        with self.assertRaises(ErrorCrawler):
            cliente._descargar(BASE)
        self.assertEqual(cliente.sesion.get.call_count, 1)
        cliente.cerrar()


class FlujoTests(unittest.TestCase):
    def setUp(self):
        self.temporal = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporal.cleanup)
        self.salida = Path(self.temporal.name) / "animes.csv"
        self.inicio = BASE + "/directorio"
        self.paginas = {self.inicio: directorio(["uno", "dos"], "/directorio?p=2"),
                        BASE + "/uno/": ficha("Uno"), BASE + "/dos/": ficha("Dos"),
                        BASE + "/directorio?p=2": directorio(["dos", "tres"]),
                        BASE + "/tres/": ficha("Tres")}

    def filas(self):
        with self.salida.open(encoding="utf-8-sig", newline="") as archivo:
            return list(csv.DictReader(archivo))

    def test_limite_csv_tres_columnas_y_reanudar_sin_duplicar(self):
        cliente = ClienteFalso(self.paginas)
        reporte = ejecutar(self.inicio, 2, self.salida, cliente)
        self.assertTrue(reporte["completo"])
        self.assertEqual(len(self.filas()), 2)
        self.assertEqual(set(self.filas()[0]), {"titulo", "resumen", "genero"})
        self.assertTrue(self.salida.read_bytes().startswith(b"\xef\xbb\xbf"))
        siguiente = ClienteFalso(self.paginas)
        reporte = ejecutar(self.inicio, 3, self.salida, siguiente)
        self.assertTrue(reporte["completo"])
        self.assertEqual([f["titulo"] for f in self.filas()], ["Uno", "Dos", "Tres"])
        self.assertNotIn(BASE + "/uno/", siguiente.consultadas)
        self.assertNotIn(BASE + "/dos/", siguiente.consultadas)

    def test_objetivo_cumplido_no_hace_mas_peticiones(self):
        ejecutar(self.inicio, 2, self.salida, ClienteFalso(self.paginas))
        self.salida.unlink()  # Simula una interrupción entre guardar el estado y el CSV.
        cliente = ClienteFalso({})
        reporte = ejecutar(self.inicio, 2, self.salida, cliente)
        self.assertEqual(reporte["peticiones_ejecucion"], 0)
        self.assertTrue(cliente.cerrado)
        self.assertEqual(len(self.filas()), 2)

    def test_reanuda_si_una_fila_guardada_sigue_en_la_cola(self):
        ejecutar(self.inicio, 1, self.salida, ClienteFalso(self.paginas))
        estado = cargar_estado(self.salida, self.inicio)
        estado["pendientes"].insert(0, BASE + "/uno/")
        guardar(self.salida, estado)
        cliente = ClienteFalso(self.paginas)
        reporte = ejecutar(self.inicio, 3, self.salida, cliente)
        self.assertTrue(reporte["completo"])
        self.assertNotIn(BASE + "/uno/", cliente.consultadas)
        self.assertEqual(len(self.filas()), 3)

    def test_interrupcion_conserva_pendiente_y_no_duplica(self):
        cliente = ClienteFalso(self.paginas, interrumpir=BASE + "/dos/")
        reporte = ejecutar(self.inicio, 3, self.salida, cliente)
        self.assertEqual(reporte["motivo"], "interrumpido")
        estado = cargar_estado(self.salida, self.inicio)
        self.assertEqual(estado["pendientes"][0], BASE + "/dos/")
        self.assertEqual(len(self.filas()), 1)
        reporte = ejecutar(self.inicio, 3, self.salida, ClienteFalso(self.paginas))
        self.assertTrue(reporte["completo"])
        self.assertEqual(len(self.filas()), 3)

    def test_presupuesto_guarda_avance_y_no_declara_exito(self):
        reporte = ejecutar(self.inicio, 3, self.salida, ClienteFalso(self.paginas, presupuesto=3))
        self.assertFalse(reporte["completo"])
        self.assertEqual(reporte["registros"], 1)
        self.assertEqual(reporte["peticiones_ejecucion"], 3)

    def test_fichas_incompletas_se_reportan_y_se_buscan_reemplazos(self):
        self.paginas[BASE + "/uno/"] = "<h3>Incompleta</h3>"
        reporte = ejecutar(self.inicio, 2, self.salida, ClienteFalso(self.paginas))
        self.assertTrue(reporte["completo"])
        self.assertEqual(reporte["errores_acumulados"], 1)
        self.assertEqual([f["titulo"] for f in self.filas()], ["Dos", "Tres"])

    def test_catalogo_agotado_no_declara_exito(self):
        reporte = ejecutar(self.inicio, 4, self.salida, ClienteFalso(self.paginas))
        self.assertFalse(reporte["completo"])
        self.assertEqual(reporte["motivo"], "catalogo_agotado")
        self.assertEqual(reporte["registros"], 3)

    def test_no_sobrescribe_csv_ajeno_o_estado_de_otra_url(self):
        self.salida.write_text("archivo existente", encoding="utf-8")
        with self.assertRaises(ValueError):
            cargar_estado(self.salida, self.inicio)
        self.assertEqual(self.salida.read_text(), "archivo existente")


if __name__ == "__main__":
    unittest.main()
