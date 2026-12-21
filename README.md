---
title: FakeNews Detector AI
emoji: 📰
colorFrom: indigo
colorTo: purple
sdk: gradio
app_file: app.py
pinned: false
---

# FakeNews Detector AI

Aplicación académica que analiza patrones textuales asociados a noticias reales o falsas mediante aprendizaje automático.

## Funcionamiento
- Conjunto de datos: ISOT Fake News Dataset (`True.csv` y `Fake.csv`).
- Preprocesamiento de texto y representación TF-IDF.
- Clasificador de Regresión Logística para la predicción mostrada en la interfaz.
- Traducción español-inglés mediante Helsinki-NLP/opus-mt-es-en.
- Búsqueda de referencias web y registro local de análisis.

## Importante
Este sistema es experimental. No certifica la veracidad de una noticia ni sustituye la verificación periodística. La puntuación mostrada es la probabilidad estimada por el clasificador, no una garantía de exactitud.

## Configuración opcional de Anthropic
Para habilitar la conclusión redactada por IA:
1. Abre **Settings → Variables and secrets** en tu Space.
2. Añade un secreto llamado `ANTHROPIC_API_KEY`.
3. Introduce allí tu clave privada. No la publiques en el código ni la compartas en chats.

Sin esa clave, el detector y la búsqueda web pueden seguir funcionando; la conclusión de Anthropic no estará disponible.

## Autor
Proyecto académico — Lionel Randy Quispe Coa.
