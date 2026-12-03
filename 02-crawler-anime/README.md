# Web crawler de JKAnime

Proyecto para la materia **Fundamentos de Inteligencia Artificial**. Recibe una URL de JKAnime, descubre fichas de anime y exporta **título, resumen y género** a un CSV. El objetivo habitual es reunir **500 a 1000 registros completos**, sin duplicar la misma ficha.

## Preparación en Windows

Requiere Python 3.10 o superior. Desde esta carpeta, en PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

El entorno ya está preparado en este equipo. No es necesario activar el entorno ni cambiar la política de ejecución de PowerShell.

## Ejecutar

Para introducir la URL mediante una pregunta en la terminal:

```powershell
.\.venv\Scripts\python.exe crawler.py
```

Presiona Enter para usar `https://jkanime.net/`. Por defecto se buscan 500 registros y se escribe `datos/animes.csv`.

Para obtener 500 registros con un presupuesto máximo de 1000 peticiones HTTP:

```powershell
.\.venv\Scripts\python.exe crawler.py --url https://jkanime.net/ --limite 500 --max-peticiones 1000
```

Para ampliar el mismo conjunto hasta 1000 registros:

```powershell
.\.venv\Scripts\python.exe crawler.py --url https://jkanime.net/ --limite 1000
```

El programa reanuda automáticamente el archivo de estado y conserva lo recopilado. Para una ejecución independiente, cambia `--salida`, por ejemplo `--salida datos/otro_conjunto.csv`. La URL inicial debe coincidir con la del estado existente.

**Registros y peticiones son cantidades distintas.** Un registro es una ficha con sus tres campos completos. También se consulta `robots.txt` y cada página del directorio, con 30 fichas por página al desarrollar el proyecto. Por eso, 1000 registros requieren más de 1000 peticiones HTTP; las fichas incompletas y los reintentos también consumen peticiones. `--limite` controla registros y `--max-peticiones` controla consultas HTTP por ejecución. El reporte muestra ambas cantidades.

Para una prueba corta, con archivos separados:

```powershell
.\.venv\Scripts\python.exe crawler.py --url https://jkanime.net/ --limite 3 --salida datos/prueba.csv
```

Se admiten objetivos entre 1 y 1000 para permitir estas pruebas; para la entrega se utilizan 500–1000. La pausa mínima y predeterminada es de un segundo entre inicios de peticiones; una recopilación puede tardar varios minutos.

## Resultado

El CSV tiene exactamente este encabezado:

```csv
titulo,resumen,genero
```

- `titulo`: nombre publicado en la ficha.
- `resumen`: sinopsis completa de la ficha, con espacios y saltos de línea normalizados. No se sustituye por la descripción truncada de los buscadores.
- `genero`: todos los géneros de la ficha, sin repetir, separados por ` | `.

Se usa UTF-8 con BOM para conservar los acentos al abrirlo en Excel. El separador de columnas es la coma; comas y comillas dentro del resumen se escapan con el módulo `csv`. Si Excel muestra una sola columna, importa desde **Datos → Desde texto/CSV**, eligiendo UTF-8 y coma.

Junto al CSV se generan:

- `animes.estado.json`: URL inicial, cola pendiente, páginas visitadas, registros con URL de origen, errores y total histórico de peticiones. Permite continuar sin volver a solicitar las fichas guardadas.
- `animes.reporte.json`: objetivo, número de registros, peticiones de esta ejecución y acumuladas, errores, duración y motivo de finalización.

Los nombres se ajustan automáticamente al indicado por `--salida`. Conserva el CSV y su estado juntos. Si interrumpes con **Ctrl+C**, espera a que aparezca el mensaje de guardado antes de cerrar la terminal. Para reanudar, repite el comando. Cierra el CSV en Excel mientras el crawler lo actualiza.

Una ficha sin alguno de los tres campos se omite y se registra en el estado; el crawler continúa buscando otras fichas hasta completar el objetivo o agotar el catálogo. No inventa valores para completar registros.

## Cómo funciona

1. Valida que la URL pertenezca a JKAnime. La portada se transforma en la URL de su directorio. También se admite una ficha individual: se procesa primero y después se continúa por el directorio.
2. Consulta `robots.txt` e interpreta sus permisos y su pausa, si existe.
3. Lee el objeto JSON `var animes = {...}` incluido en el HTML del directorio. Esto permite descubrir enlaces aunque las tarjetas se dibujen con JavaScript. El JSON se analiza como datos; no se ejecutan scripts.
4. Mantiene una **frontera de exploración** mediante una cola FIFO: las fichas encontradas y la siguiente página del directorio se añaden al final. Un conjunto de URL conocidas evita volver a encolarlas.
5. Descarga las fichas y extrae los campos con Beautiful Soup. Los selectores observados son `.anime_info h3`, `.anime_info p.scroll` y la lista etiquetada `Generos:`.
6. Guarda el avance y reconstruye el CSV desde el estado mediante archivos temporales. El estado se escribe primero, de modo que el CSV puede recuperarse en la próxima ejecución si una interrupción ocurre durante su escritura.
7. Termina al alcanzar el objetivo, agotar la frontera, llegar al presupuesto HTTP o encontrar un impedimento para continuar.

Para explicar el proyecto en clase, las páginas constituyen los **estados**, los enlaces son las **transiciones**, la cola es la **frontera**, las URL conocidas evitan **ciclos** y alcanzar la cantidad de registros es la **condición de parada**. Es un recorrido dirigido con cola FIFO por el catálogo y sus fichas; no recorre todos los enlaces del sitio. La extracción es por reglas y no necesita entrenar un modelo. El CSV puede utilizarse después como conjunto de datos para clasificación de géneros o análisis de texto.

El costo principal son las descargas: aproximadamente una por ficha revisada y otra por página de directorio, más `robots.txt` y posibles reintentos. El análisis depende del tamaño del HTML. El estado mantiene en memoria y disco los registros y las URL encontradas.

## Opciones

| Opción | Predeterminado | Función |
| --- | --- | --- |
| `--url` | Pregunta en terminal | Portada, directorio o ficha de JKAnime. |
| `--limite` | `500` | Objetivo de registros completos; máximo 1000. |
| `--salida` | `datos/animes.csv` | Ruta del CSV y archivos asociados. |
| `--pausa` | `1` | Intervalo mínimo en segundos entre peticiones; mínimo 1. |
| `--timeout` | `30` | Tiempo de espera de conexión y lectura de cada petición. |
| `--reintentos` | `2` | Reintentos por fallos de red, HTTP 429 o HTTP 5xx; de 0 a 5. |
| `--max-peticiones` | Sin tope adicional | Presupuesto HTTP por ejecución, incluyendo robots, reintentos y redirecciones. |

El programa descarga únicamente HTML y metadatos del dominio elegido. No descarga imágenes, episodios ni videos. No sigue enlaces a otros dominios, ni redirecciones externas. HTTP 401/403 detiene el proceso; HTTP 429 respeta `Retry-After` y reintenta, o guarda y termina si la espera requerida supera un minuto. Cinco errores consecutivos o un directorio ilegible también detienen la ejecución para revisar el problema.

Los códigos de salida son `0` si se completó el objetivo, `1` si hay un problema de entrada o de archivos y `2` si el objetivo quedó pendiente. Como cualquier scraper basado en la estructura HTML, los selectores deberán ajustarse si el sitio cambia.

## Verificación

Las pruebas no hacen consultas a Internet:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Comprueban extracción completa y acentos, géneros sin duplicados, paginación JSON, dominio permitido, CSV con tres columnas, pausa y permisos de robots, reintentos, presupuesto HTTP, interrupción, reanudación y finalización sin anunciar éxito cuando faltan registros.

### Ejecución verificada

El conjunto incluido en `datos/animes.csv` contiene **500 registros completos**, obtenidos mediante **537 peticiones HTTP** en aproximadamente 10 minutos. Se omitieron 17 fichas que no publicaban género. El detalle de estas fichas está en `datos/animes.estado.json` y las métricas de la ejecución en `datos/animes.reporte.json`.

La revisión del archivo final confirmó las tres columnas solicitadas, cero campos vacíos, cero filas repetidas, cero URL duplicadas y cero caracteres de reemplazo por problemas de codificación. Las **22 pruebas automáticas** pasaron.

La estructura se revisó contra la [portada de JKAnime](https://jkanime.net/), su [directorio](https://jkanime.net/directorio), una [ficha de anime](https://jkanime.net/one-piece/) y su [robots.txt](https://jkanime.net/robots.txt) durante el desarrollo.
