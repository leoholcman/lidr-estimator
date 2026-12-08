# Sanity check de embeddings

Modelo: `text-embedding-3-small` (1536 dimensiones). Similitud calculada con `scripts/compare.py` (coseno a mano, sin numpy).

| Pareja | Texto A | Texto B | Esperado | Coseno |
|---|---|---|---|---|
| A — cercana | OAuth 2.0 authentication backend with JWT sessions | Single sign-on login with OpenID Connect and refresh tokens | > 0.6 | **0.506** |
| A' — cercana, reformulada | OAuth 2.0 login with JWT tokens | User authentication using OAuth2 and JSON Web Tokens | > 0.6 | **0.748** |
| B — lejana | OAuth 2.0 authentication backend with JWT sessions | Warehouse inventory barcode scanning for forklifts | < 0.4 | **0.071** |
| C — ambigua | Backend services | API development | ? | **0.541** |
| Extra — mismo texto, otro idioma | Login con OAuth 2.0 y tokens JWT | OAuth 2.0 login with JWT tokens | alta | **0.800** |

## Comentario

- La pareja A quedó en 0.51, abajo del 0.6 esperado: son el mismo tema (autenticación) pero con vocabulario distinto (OAuth/JWT vs SSO/OpenID). Cuando los dos textos dicen lo mismo con otras palabras (A') sube a 0.75. El modelo mide parecido de significado *y* de vocabulario, no "mismo dominio".
- La lejana da 0.07, bien abajo. Ojo que en otros pares sin relación suele dar 0.2-0.3, no 0: el piso no es cero.
- La ambigua (0.54) queda casi igual que la pareja A. Con frases tan cortas no hay contexto: por eso los chunks llevan el encabezado del presupuesto padre.
- Español vs inglés da 0.80: el modelo es multilingüe y se puede buscar en español sobre presupuestos escritos en inglés.
- Conclusión: un umbral fijo de 0.6 sacado de la consigna habría descartado A. El umbral se calibra con los datos propios, no se copia.
