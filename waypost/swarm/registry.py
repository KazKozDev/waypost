"""What publishers publish: data, not model knowledge (docs/swarm-target-architecture.md, 3.0).

Each profile says which indicator, for which entity, of which kind (forecast
or actual) a publisher puts out, and how far ahead. A cell of a request that
no profile covers is infeasible before any agent starts: absence is a fact
from this table, never something an agent is sent to prove.

Provenance: curated. "checked" means a live run established it from the
publisher's own pages (ECB: euro area only; INE: actual data only). Horizons
marked "assumed" are the publishers' usual practice and should be confirmed
from fetched documents when a run sees them.
"""
from __future__ import annotations

# Entities: ISO-like codes. EA = euro area.
EURO_AREA = ("AT", "BE", "CY", "DE", "EE", "ES", "FI", "FR", "GR", "HR", "IE", "IT",
             "LT", "LU", "LV", "MT", "NL", "PT", "SI", "SK")
EU = EURO_AREA + ("BG", "CZ", "DK", "HU", "PL", "RO", "SE")

ENTITIES = {
    "ES": {"names": {"ru": "Испания", "en": "Spain", "es": "España"},
           "aliases": ("испани", "spain", "spanish", "españa", "espana", "españ")},
    "EA": {"names": {"ru": "еврозона", "en": "euro area", "es": "zona del euro"},
           "aliases": ("еврозон", "euro area", "eurozone", "euro zone", "zona del euro", "zona euro")},
    "DE": {"names": {"ru": "Германия", "en": "Germany", "es": "Alemania"},
           "aliases": ("германи", "germany", "alemania", "deutschland")},
    "FR": {"names": {"ru": "Франция", "en": "France", "es": "Francia"},
           "aliases": ("франци", "france", "francia")},
    "IT": {"names": {"ru": "Италия", "en": "Italy", "es": "Italia"},
           "aliases": ("итали", "italy", "italia")},
    "PT": {"names": {"ru": "Португалия", "en": "Portugal", "es": "Portugal"},
           "aliases": ("португали", "portugal")},
}

INDICATORS = {
    "inflation": {"names": {"ru": "инфляция (среднегодовая, % г/г)", "en": "inflation (annual average, % y/y)",
                            "es": "inflación (media anual, %)"},
                  "aliases": ("инфляц", "inflation", "inflación", "inflacion", "hicp", "ипц", "cpi",
                              "ipca", "consumer prices", "precios de consumo"),
                  # Words a document passage uses for it, in the publishers' languages.
                  "terms": ("inflation", "inflación", "hicp", "ipca", "ipc", "cpi", "precios", "prices",
                            "pcpi", "consumer price")},
    "gdp": {"names": {"ru": "рост ВВП (% г/г)", "en": "GDP growth (% y/y)", "es": "crecimiento del PIB (%)"},
            "aliases": ("ввп", "gdp", "pib", "economic growth", "экономическ рост"),
            "terms": ("gdp", "pib", "growth", "crecimiento", "output")},
    "unemployment": {"names": {"ru": "безработица (%)", "en": "unemployment rate (%)", "es": "tasa de paro (%)"},
                     "aliases": ("безработиц", "unemployment", "desempleo", "paro"),
                     "terms": ("unemployment", "paro", "desempleo")},
}

ALL_INDICATORS = tuple(INDICATORS)

# coverage: (indicators, entities, kind, horizon in years from the current
# year: (first, last); "latest" for actual data), basis.
PUBLISHERS = {
    "bde": {"names": {"ru": "Банк Испании", "en": "Banco de España", "es": "Banco de España"},
            "aliases": ("банк испании", "банка испании", "banco de españa", "banco de espana", "bank of spain",
                        "bde"),
            "domains": ("bde.es",),
            "coverage": [(("inflation", "gdp", "unemployment"), ("ES",), "forecast", (0, 2), "assumed")],
            "queries": ("Banco de España proyecciones macroeconómicas {year}",)},
    "ecb": {"names": {"ru": "ЕЦБ", "en": "European Central Bank", "es": "Banco Central Europeo"},
            "aliases": ("ецб", "европейский центральный банк", "european central bank", "ecb",
                        "banco central europeo", "bce"),
            "domains": ("ecb.europa.eu",),
            "coverage": [(("inflation", "gdp", "unemployment"), ("EA",), "forecast", (0, 2),
                          "checked: euro area only, no country breakdown")],
            "queries": ("ECB staff macroeconomic projections euro area {year}",)},
    "ec": {"names": {"ru": "Еврокомиссия", "en": "European Commission", "es": "Comisión Europea"},
           "aliases": ("еврокомисси", "европейская комиссия", "европейской комиссии", "european commission",
                       "dg ecfin", "comisión europea", "comision europea"),
           "domains": ("economy-finance.ec.europa.eu", "commission.europa.eu", "ec.europa.eu"),
           "coverage": [(("inflation", "gdp", "unemployment"), EU + ("EA",), "forecast", (0, 2), "assumed")],
           "queries": ("European Commission economic forecast {entity_en} {year}",)},
    "imf": {"names": {"ru": "МВФ", "en": "International Monetary Fund", "es": "Fondo Monetario Internacional"},
            "aliases": ("мвф", "международный валютный фонд", "imf", "international monetary fund", "fmi"),
            "domains": ("imf.org",),
            "coverage": [(("inflation", "gdp", "unemployment"), ("*",), "forecast", (0, 5), "assumed")],
            "queries": ("IMF World Economic Outlook {entity_en} inflation projections {year}",)},
    "ine": {"names": {"ru": "INE", "en": "INE (Spain)", "es": "Instituto Nacional de Estadística"},
            "aliases": ("ine", "instituto nacional de estadística", "instituto nacional de estadistica",
                        "национальный институт статистики"),
            "domains": ("ine.es",),
            "coverage": [(("inflation", "gdp", "unemployment"), ("ES",), "actual", "latest",
                          "checked: actual data only, no forecasts")],
            "queries": ("INE IPC último dato {year}",)},
}

# Words a link to a document of this kind uses, in the publishers' languages
# (the LinkPicker is shown only links that name the indicator, a period of
# an open cell, or the kind).
KIND_TERMS = {
    "forecast": ("projection", "proyecci", "forecast", "previsi", "outlook", "perspectiv", "prognos", "weo",
                 "прогноз", "datamapper", "database", "statistical annex", "anexo estad"),
    "actual": ("press release", "nota de prensa", "prensa", "último dato", "ultimo dato", "release", "data",
               "dato", "index", "índice", "indice"),
}
