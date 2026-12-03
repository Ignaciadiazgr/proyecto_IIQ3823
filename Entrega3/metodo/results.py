
"""
Funciones para organizar, imprimir y graficar la comparación
SteadyCom vs Community MOMA.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from metodo.steadycom_adapted import steadycom_rangos_mu_fijo


def _obtener_organismos(resultados):
    """
    Obtiene dinámicamente los organismos considerados
    en el análisis, incluyendo residentes e invasores.
    """

    organismos = []

    # Residentes e invasores
    for grupo in ("residentes", "invasores"):
        for org in resultados.get(grupo, []):
            if org not in organismos:
                organismos.append(org)

    # Abundancias de referencia
    for clave in (
        "abundancias_steadycom",
        "abundancias_referencia_residentes"
    ):
        for org in resultados.get(clave, {}):
            if org not in organismos:
                organismos.append(org)

    # Abundancias obtenidas por MOMA
    for fila in resultados.get("filas", []):
        abundancias = fila.get("abundancias") or {}

        for org in abundancias:
            if org not in organismos:
                organismos.append(org)

    return organismos


def resultados_a_dataframe(resultados):
    """
    Genera un DataFrame con una fila por alpha.

    Incluye:
        - Alpha y crecimiento comunitario.
        - Estado y factibilidad.
        - Función objetivo y tiempo de resolución.
        - Costos metabólicos.
        - Abundancias MOMA y referencias.
    """

    organismos = _obtener_organismos(resultados)

    abund_sc = resultados.get("abundancias_steadycom", {})
    abund_ref = resultados.get(
        "abundancias_referencia_residentes", {}
    )

    registros = []

    for fila in resultados.get("filas", []):

        registro = {
            "alpha": fila.get("alpha"),
            "mu": fila.get("mu"),
            "status": fila.get("status"),
            "factible": fila.get("factible", False),
            "objetivo": fila.get("objetivo"),
            "cost_residentes": fila.get("cost_residentes"),
            "cost_invasores": fila.get("cost_invasores"),
            "cost_total": fila.get("cost_total"),
            "tiempo": fila.get("tiempo")
        }

        abund_moma = fila.get("abundancias") or {}

        for org in organismos:

            registro[f"{org}_MOMA"] = abund_moma.get(org)

            rangos_moma = (
                fila.get("rangos_moma") or {}
            )

            rangos_sc = (
                fila.get("rangos_steadycom") or {}
            )

            rango_moma = rangos_moma.get(org, {})
            rango_sc = rangos_sc.get(org, {})

            registro[f"{org}_MOMA_min"] = (
                rango_moma.get("min")
            )

            registro[f"{org}_MOMA_max"] = (
                rango_moma.get("max")
            )

            registro[f"{org}_SteadyCom_min"] = (
                rango_sc.get("min")
            )

            registro[f"{org}_SteadyCom_max"] = (
                rango_sc.get("max")
            )

            # Se prioriza la referencia de residentes si existe
            if org in abund_ref:
                registro[f"{org}_Referencia"] = abund_ref[org]
            else:
                registro[f"{org}_Referencia"] = abund_sc.get(org)

        registros.append(registro)

    return pd.DataFrame(registros)


def imprimir_resumen(resultados, decimales=6):
    """
    Imprime un resumen del barrido y devuelve el DataFrame.
    """

    print("=" * 65)
    print("COMPARACIÓN STEADYCOM vs COMMUNITY MOMA")
    print("=" * 65)

    mu_steadycom = resultados.get("mu_steadycom")
    mu_techo = resultados.get("mu_techo")

    if mu_steadycom is not None:
        print(
            f"Mu máximo SteadyCom reportado : "
            f"{mu_steadycom:.{decimales}f}"
        )

    if mu_techo is not None:
        print(
            f"Mu techo del barrido     : "
            f"{mu_techo:.{decimales}f}"
        )

    print("\nUna solución de referencia de SteadyCom:")

    abund_sc = resultados.get("abundancias_steadycom", {})

    if abund_sc:
        for org, x in abund_sc.items():
            print(f"  {org}: {x:.{decimales}f}")
    else:
        print("  No hay abundancias de referencia SteadyCom.")

    print("\nAbundancias de referencia de residentes:")

    abund_ref = resultados.get(
        "abundancias_referencia_residentes", {}
    )

    if abund_ref:
        for org, x in abund_ref.items():
            print(f"  {org}: {x:.{decimales}f}")
    else:
        print("  No hay residentes con abundancias de referencia.")

    df = resultados_a_dataframe(resultados)

    if df.empty:
        print("\nNo hay resultados disponibles para el barrido.")
        return df

    factibles = df[df["factible"] == True]

    print("\nResumen de resoluciones:")
    print(f"  Resoluciones ejecutadas : {len(df)}")
    print(f"  Soluciones factibles    : {len(factibles)}")
    print(f"  Sin solución factible   : {len(df) - len(factibles)}")

    if not factibles.empty:

        mejor = factibles.loc[factibles["mu"].idxmax()]

        print(
            f"\nMayor mu MOMA factible en el barrido: "
            f"{mejor['mu']:.{decimales}f}"
        )

        print(
            f"Alpha correspondiente              : "
            f"{mejor['alpha']:.{decimales}f}"
        )

        if pd.notna(mejor["cost_total"]):
            print(
                f"Costo total correspondiente         : "
                f"{mejor['cost_total']:.{decimales}f}"
            )

        print(
            f"Estado de optimización               : "
            f"{mejor['status']}"
        )

    else:
        print("\nNo se encontraron soluciones MOMA factibles en el barrido.")

    return df



def graficar_costo_metabolico(resultados, ax=None):
    """
    Grafica los costos metabólicos de residentes e invasores
    y el costo total en función del crecimiento comunitario.

    Si no existen residentes, su costo se considera cero.
    """

    filas = resultados.get("filas", [])

    # Extraer únicamente soluciones factibles
    datos = [
        fila
        for fila in filas
        if fila.get("factible", False)
        and fila.get("objetivo") is not None
    ]

    if not datos:
        raise ValueError(
            "No hay soluciones factibles para graficar."
        )

    datos.sort(key=lambda fila: fila["mu"])

    mu = [fila["mu"] for fila in datos]

    costo_residentes = [
        fila.get("cost_residentes")
        if fila.get("cost_residentes") is not None
        else 0.0
        for fila in datos
    ]

    costo_invasores = [
        fila.get("cost_invasores")
        if fila.get("cost_invasores") is not None
        else 0.0
        for fila in datos
    ]

    costo_total = [
        fila.get("cost_total")
        if fila.get("cost_total") is not None
        else (
            (fila.get("cost_residentes") or 0.0)
            + (fila.get("cost_invasores") or 0.0)
        )
        for fila in datos
    ]

    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 5))
    else:
        fig = ax.figure

    ax.plot(
        mu,
        costo_residentes,
        marker="o",
        linewidth=2,
        label="Residentes"
    )

    ax.plot(
        mu,
        costo_invasores,
        marker="s",
        linewidth=2,
        label="Invasores"
    )

    ax.plot(
        mu,
        costo_total,
        marker="^",
        linewidth=2,
        linestyle="--",
        label="Costo total"
    )

    ax.set_xlabel(r"Tasa de crecimiento comunitario ($\mu$)")
    ax.set_ylabel("Costo metabólico (función objetivo)")
    ax.set_title("Costo metabólico vs. crecimiento comunitario")

    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()

    return fig, ax



def graficar_rangos_abundancias(
    resultados,
    medio=None
):
    """
    Grafica los rangos de abundancia de SteadyCom y
    Community MOMA para cada crecimiento del barrido.

    Genera una figura independiente para cada organismo.

    Los rangos se recuperan directamente de los
    resultados, sin ejecutar nuevas optimizaciones.
    """

    com = resultados["comunidad"]
    organismos = list(com.organisms)

    filas = sorted(
        [
            fila
            for fila in resultados["filas"]
            if fila.get("mu") is not None
        ],
        key=lambda fila: fila["mu"]
    )

    if not filas:
        raise ValueError(
            "No existen resultados para graficar."
        )

    mus = np.array([
        fila["mu"]
        for fila in filas
    ], dtype=float)

    # --------------------------------------------------------
    # Recuperar rangos calculados durante el barrido
    # --------------------------------------------------------

    rangos_sc = [
        fila.get("rangos_steadycom")
        for fila in filas
    ]

    rangos_moma = [
        fila.get("rangos_moma")
        for fila in filas
    ]

    figuras = {}

    colores = {
        org: f"C{i % 10}"
        for i, org in enumerate(organismos)
    }

    colores["SteadyCom"] = "gray"  # Azul para SteadyCom

    # --------------------------------------------------------
    # Una figura por organismo
    # --------------------------------------------------------

    for org in organismos:

        def extraer(rangos, extremo):

            if rangos is None:
                return np.nan

            valor = rangos.get(
                org, {}
            ).get(extremo)

            if valor is None:
                return np.nan

            return float(valor)

        sc_min = np.array([
            extraer(r, "min")
            for r in rangos_sc
        ])

        sc_max = np.array([
            extraer(r, "max")
            for r in rangos_sc
        ])

        moma_min = np.array([
            extraer(r, "min")
            for r in rangos_moma
        ])

        moma_max = np.array([
            extraer(r, "max")
            for r in rangos_moma
        ])

        # ----------------------------------------------------
        # Graficar
        # ----------------------------------------------------

        fig, ax = plt.subplots(figsize=(9, 5))

        # Rango SteadyCom.
        ax.fill_between(
            mus,
            sc_min,
            sc_max,
            color=colores["SteadyCom"],
            alpha=0.25,
            label="SteadyCom"
        )

        # Límites SteadyCom.
        ax.plot(
            mus,
            sc_min,
            color=colores["SteadyCom"],
            linestyle="--",
            linewidth=1.5
        )

        ax.plot(
            mus,
            sc_max,
            color=colores["SteadyCom"],
            linestyle="--",
            linewidth=1.5
        )

        # Rango MOMA.
        ax.fill_between(
            mus,
            moma_min,
            moma_max,
            color=colores[org],
            alpha=0.30,
            label="Community MOMA"
        )

        # Límites MOMA.
        ax.plot(
            mus,
            moma_min,
            color=colores[org],
            linewidth=1.8,
            marker="o",
            markersize=3
        )

        ax.plot(
            mus,
            moma_max,
            color=colores[org],
            linewidth=1.8,
            marker="o",
            markersize=3
        )

        # ----------------------------------------------------
        # Formato
        # ----------------------------------------------------

        ax.set(
            title=f"Abundancia relativa de {org}" + " (invasor)" * (org in resultados.get("invasores", [])),
            xlabel=r"Crecimiento comunitario ($\mu$)",
            ylabel="Abundancia relativa",
            ylim=(-0.02, 1.02)
        )

        ax.grid(alpha=0.2)
        ax.legend()

        fig.tight_layout()

        figuras[org] = fig

    return figuras



def validar_rangos(resultados, tolerancia=1e-5):
    """
    Verifica que los rangos MOMA estén contenidos dentro de los rangos factibles de SteadyCom.
    """

    inconsistencias = []

    for fila in resultados["filas"]:

        mu = fila["mu"]

        rangos_moma = fila.get("rangos_moma")
        rangos_sc = fila.get("rangos_steadycom")

        if rangos_moma is None or rangos_sc is None:
            continue

        for org in rangos_moma:

            moma = rangos_moma[org]
            sc = rangos_sc.get(org, {})

            valores = [
                moma.get("min"),
                moma.get("max"),
                sc.get("min"),
                sc.get("max")
            ]

            if any(v is None for v in valores):
                continue

            if (
                moma["min"] < sc["min"] - tolerancia
                or moma["max"] > sc["max"] + tolerancia
                or moma["min"] > moma["max"] + tolerancia
            ):

                inconsistencias.append({
                    "mu": mu,
                    "organismo": org,
                    "SC_min": sc["min"],
                    "SC_max": sc["max"],
                    "MOMA_min": moma["min"],
                    "MOMA_max": moma["max"]
                })

    if inconsistencias:

        print(
            f"Se encontraron {len(inconsistencias)} "
            "inconsistencias."
        )

    else:

        print(
            "No se detectaron inconsistencias entre "
            "los rangos disponibles."
        )

    return pd.DataFrame(inconsistencias)
