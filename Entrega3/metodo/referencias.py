
"""
Cálculo de referencias metabólicas para organismos individuales mediante pFBA y de referencias 
comunitarias mediante SteadyCom.

- pFBA individual:
    Calcula el crecimiento máximo y los flujos metabólicos de cada
    organismo por separado.

- SteadyCom comunitario:
    Calcula la tasa de crecimiento máxima de la comunidad y las
    abundancias relativas de sus organismos.

"""

import cobra
from .steadycom_adapted import SteadyCom
from reframed import from_cobrapy
from reframed.community.model import Community
from reframed.core.model import ReactionType
import contextlib
import io

# Parámetros globales
COTA = 100    # cota de intercambios no listados / secrecion y flujos internos no acotados


def aplicar_medio(modelo, medio):
    """
    Aplica las restricciones de un medio de cultivo a un modelo COBRApy.

    ENTRADAS
    ----------
    modelo : cobra.Model
        Modelo metabólico individual.
    medio : dict
        Diccionario con formato:
        {
            "glc__D_e": (-10, 1000),
            "o2_e": (-15, 1000),
            ...
        }

    SALIDAS
    -------
    modelo : cobra.Model
        Copia del modelo con las restricciones ambientales aplicadas.
    """

    modelo = modelo.copy()
    for reaccion in modelo.exchanges:
        # para robustez
        if len(reaccion.metabolites) != 1:
            raise ValueError(f"El intercambio {reaccion.id} no contiene exactamente un metabolito.")

        metabolito = next(iter(reaccion.metabolites)).id
        # Si el metabolito no está en el medio, se impide su captación.
        lb, ub = medio.get(metabolito, (0.0, reaccion.upper_bound))
        reaccion.bounds = (float(lb), float(ub))

    return modelo


def adaptar_medio_comunidad(modelos, medio):
    """
    Filtra el medio de cultivo considerando únicamente los
    metabolitos con intercambios en los organismos presentes.

    No modifica las cotas de los metabolitos disponibles
    ni el diccionario del medio original.
    """

    disponibles = set()

    for modelo in modelos.values():

        for rxn in modelo.exchanges:

            if len(rxn.metabolites) != 1:
                continue

            met = next(iter(rxn.metabolites))
            disponibles.add(met.id)

    medio_adaptado = {
        met: cotas
        for met, cotas in medio.items()
        if met in disponibles
    }

    return medio_adaptado


def calcular_referencia_fba(modelo, medio):
    """
    Calcula la referencia metabólica de un organismo mediante FBA,
    sin imponer un criterio adicional de parsimonia (cambio con respecto a E2).
    """

    modelo_medio = aplicar_medio(modelo, medio)

    # Maximización del crecimiento individual.
    solucion_fba = modelo_medio.optimize()

    if solucion_fba.status != "optimal":
        raise RuntimeError(
            f"FBA individual no óptimo para {modelo.id}. "
            f"Estado: {solucion_fba.status}"
        )

    return {
        "mu_max": float(solucion_fba.objective_value),
        "flujos": solucion_fba.fluxes.to_dict(),
        "solucion": solucion_fba,
        "modelo": modelo_medio
    }


def calcular_referencias_individuales(modelos, medios_ref):
    """
    Calcula las referencias metabólicas FBA de todos los organismos.
    """

    referencias = {}

    for organismo, modelo in modelos.items():
        if organismo not in medios_ref:
            # para robustez
            raise ValueError(
                f"No se especificó un medio de referencia para {organismo}."
            )

        medio = medios_ref[organismo]
        referencias[organismo] = calcular_referencia_fba(modelo, medio)

    return referencias


def calcular_referencia_comunitaria(modelos, medio, abs_tol=1e-5, max_iters=60):
    """
    Calcula la referencia de una comunidad mediante SteadyCom.

    Utiliza:
        - SteadyCom() de steadycom_adapted.py

    ENTRADAS
    ----------
    modelos : dict
        Diccionario {organismo: modelo COBRApy}.
    medio : dict
        Medio de cultivo compartido por la comunidad.
    abs_tol : float
        Tolerancia absoluta para la búsqueda de crecimiento.
    max_iters : int
        Número máximo de iteraciones de SteadyCom.

    SALIDAS
    -------
    dict
        mu_max : crecimiento máximo comunitario.
        abundancias : abundancias relativas de los organismos.
        solucion : solución completa de SteadyCom.
        comunidad : objeto Community de ReFramed.
    """

    # Construcción de la comunidad.
    def a_reframed(modelo: cobra.Model, org_id: str):
        """
        Convierte un modelo COBRApy a ReFramed.

        Elimina las reglas GPR de la copia del modelo para
        evitar incompatibilidades con los genes de AGORA2.
        """

        modelo_copia = modelo.copy()

        # Eliminar reglas GPR antes de convertir a ReFramed.
        for rxn in modelo_copia.reactions:
            rxn.gene_reaction_rule = ""

        # Identificar intercambios.
        ids_ex = {r.id for r in modelo_copia.exchanges}

        # Conversión a ReFramed.
        rf = from_cobrapy(modelo_copia)
        rf.id = org_id

        # Identificar compartimentos externos.
        externos = set()

        for rid in ids_ex:

            if rid not in rf.reactions:
                raise ValueError(
                    f"{org_id}: el intercambio {rid} "
                    "no existe tras from_cobrapy."
                )

            rxn = rf.reactions[rid]
            rxn.reaction_type = ReactionType.EXCHANGE

            for m_id in rxn.stoichiometry:
                externos.add(
                    rf.metabolites[m_id].compartment
                )

        for c_id in externos:
            rf.compartments[c_id].external = True

        return rf

    comunidad = Community("comunidad", [a_reframed(m, org) for org, m in modelos.items()])
    if not comunidad.merged_model.get_exchange_reactions():
        raise RuntimeError("El modelo fusionado no tiene intercambios comunitarios (R_EX_*): "
                        "revisar compartimento externo y reaction_type.")

    # Aplicación de las restricciones ambientales.
    merged = comunidad.merged_model
    restricciones, usados = {}, set()
    for rid in merged.get_exchange_reactions():
        met = next(iter(merged.reactions[rid].stoichiometry))
        base = met[2:] if met.startswith("M_") else met
        lb, ub = medio.get(base, (0.0, COTA))
        restricciones[rid] = (max(float(lb), -COTA), min(float(ub), COTA))
        usados.add(base)
    faltan = set(medio) - usados
    if faltan:
        raise ValueError(f"Metabolitos del medio ausentes en la comunidad: {sorted(faltan)}")

    # Resolución mediante la implementación adaptada
    # Silenciar los mensajes de SteadyCom y del solver
    with contextlib.redirect_stdout(io.StringIO()), \
         contextlib.redirect_stderr(io.StringIO()):

        solucion = SteadyCom(
            comunidad,
            constraints=restricciones,
            abs_tol=abs_tol,
            max_iters=max_iters,
            verbose=False
        )    
    mu_max = float(solucion.growth)
    abundancias = {organismo: float(solucion.abundance[organismo]) for organismo in modelos}

    return {
        "mu_max": mu_max,
        "abundancias": abundancias,
        "solucion": solucion,
        "comunidad": comunidad
    }



def extraer_flujos_comunitarios(referencia):
    """
    Extrae los flujos de referencia de la solución original
    de SteadyCom, sin imponer parsimonia ni una composición
    equilibrada de abundancias.

    Devuelve los flujos comunitarios y específicos utilizando
    los identificadores originales de cada organismo.
    """

    com = referencia["comunidad"]
    solucion = referencia["solucion"]
    abundancias = referencia["abundancias"]

    valores = solucion.flujos_comunitarios

    flujos_absolutos = {}
    flujos_especificos = {}

    for org, modelo in com.organisms.items():

        flujos_absolutos[org] = {}
        flujos_especificos[org] = {}

        X_ref = float(abundancias[org])

        for rid in modelo.reactions:

            clave = (org, rid)

            if clave not in com.reaction_map:
                continue

            rid_com = com.reaction_map[clave]

            valor = float(valores[rid_com])

            flujos_absolutos[org][rid] = valor

            if X_ref > 1e-9:
                flujos_especificos[org][rid] = valor / X_ref
            else:
                flujos_especificos[org][rid] = None

    return {
        "mu_ref": referencia["mu_max"],
        "abundancias": abundancias.copy(),
        "flujos_absolutos": flujos_absolutos,
        "flujos_especificos": flujos_especificos
    }



def calcular_referencias(modelos, medio_comunidad, medios_individuales, abs_tol=1e-5, max_iters=60):
    """
    Calcula las referencias individuales pFBA y comunitaria SteadyCom.
    """

    referencias_fba = calcular_referencias_individuales(modelos, medios_individuales)
    referencia_community = calcular_referencia_comunitaria(modelos, medio_comunidad, abs_tol=abs_tol, max_iters=max_iters)
    
    return {
        "fba": referencias_fba,
        "steadycom": referencia_community,
        "modelos": modelos
    }


def imprimir_referencias(referencias):
    """
    Imprime un resumen de los crecimientos y abundancias de referencia.
    """

    print("\n========== REFERENCIAS FBA INDIVIDUALES ==========")

    print(f"{'Organismo':<15}{'Crecimiento máximo':>22}")

    for organismo, ref in referencias["fba"].items():

        print(
            f"{organismo:<15}"
            f"{ref['mu_max']:>22.6f}"
        )

    print("\n========== REFERENCIA STEADYCOM COMUNITARIA ==========")

    ref_com = referencias["steadycom"]

    print(
        f"Crecimiento máximo comunitario: "
        f"{ref_com['mu_max']:.6f}"
    )

    print(f"{'Organismo':<15}{'Abundancia relativa':>22}")

    for organismo, abundancia in ref_com["abundancias"].items():

        print(
            f"{organismo:<15}"
            f"{abundancia:>22.6f}"
        )