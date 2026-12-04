from __future__ import annotations

import math
import contextlib
import io
import time
import gurobipy as gp
from gurobipy import GRB
from metodo.referencias import calcular_referencia_comunitaria, extraer_flujos_comunitarios, adaptar_medio_comunidad
from metodo.steadycom_adapted import steadycom_rangos_mu_fijo, build_problem, Status


# ============================================================
# CONFIGURACIÓN
# ============================================================

COTA = 100
PESOS_VALIDOS = ("norma", "uno")


# ============================================================
# RESTRICCIONES DEL MEDIO
# ============================================================


def constraints_medio(com, medio):

    restricciones = {}
    usados = set()

    for rxn_id in com.merged_model.get_exchange_reactions():

        rxn = com.merged_model.reactions[rxn_id]

        metabolitos = list(rxn.stoichiometry.keys())

        if len(metabolitos) != 1:
            raise ValueError(
                f"Intercambio comunitario inválido: {rxn_id}"
            )

        met_id = metabolitos[0]

        base = met_id[2:] if met_id.startswith("M_") else met_id

        lb, ub = medio.get(base, (0.0, COTA))

        restricciones[rxn_id] = (
            max(float(lb), -COTA),
            min(float(ub), COTA)
        )

        usados.add(base)

    faltantes = set(medio) - usados

    if faltantes:
        raise ValueError(
            f"Metabolitos del medio ausentes en la "
            f"comunidad: {sorted(faltantes)}"
        )

    return restricciones


# ============================================================
# CONSTRUCCIÓN DEL MODELO BASE
# ============================================================

def _modelo_base(com, medio):
    """
    Construye el modelo base de Community MOMA utilizando
    las mismas restricciones que SteadyCom.

    El crecimiento se incorporará posteriormente.
    """

    solver = build_problem(com, growth=0.0)

    gm = solver.problem

    X = {
        org: gm.getVarByName(f"x_{org}")
        for org in com.organisms
    }

    V = {
        rid: gm.getVarByName(rid)
        for rid in com.merged_model.reactions
    }

    # Eliminar las restricciones de crecimiento para
    # incorporarlas posteriormente.
    for org in com.organisms:
        gm.remove(
            gm.getConstrByName(f"g_{org}")
        )

    # Aplicar las restricciones ambientales.
    for rid, (lb, ub) in constraints_medio(com, medio).items():

        V[rid].LB = lb
        V[rid].UB = ub

    gm.update()

    return gm, X, V


# ============================================================
# RESTRICCIONES DE CRECIMIENTO
# ============================================================

def _fijar_crecimiento(gm, V, X, com, mu):
    """
    Fija el crecimiento balanceado de la comunidad:

        V_biomasa_i = mu * X_i

    Devuelve las restricciones creadas para poder
    eliminarlas antes de evaluar otro valor de mu.
    """

    restricciones = []

    for org in com.organisms:

        modelo = com.organisms[org]

        biomasa_original = modelo.biomass_reaction

        biomasa_com = com.reaction_map[
            (org, biomasa_original)
        ]

        restriccion = gm.addConstr(
            V[biomasa_com] == mu * X[org],
            name=f"crecimiento_{org}"
        )

        restricciones.append(restriccion)

    gm.update()

    return restricciones


# ============================================================
# OPTIMIZACIÓN
# ============================================================

def _optimizar(gm, tiempo_limite=600, mostrar_log=False, mip_gap=None):
    gm.Params.NonConvex = 2
    gm.Params.TimeLimit = tiempo_limite
    gm.Params.OutputFlag = int(mostrar_log)

    gm.optimize()

    print(f"Status: {gm.Status}")
    print(f"Soluciones factibles: {gm.SolCount}")

    if gm.SolCount > 0:
        print(f"Valor objetivo: {gm.ObjVal}")

    return gm.Status


# ============================================================
# COMPROBACIÓN DEL MODELO BASE
# ============================================================

def comprobar_base(
    referencias,
    medio,
    abs_tol=1e-5
):
    """
    Comprueba la consistencia del modelo comunitario
    utilizando la referencia de SteadyCom.

    Verifica factibilidad por debajo del crecimiento máximo
    y falta de factibilidad por encima de este.
    """

    com = referencias["steadycom"]["comunidad"]
    mu_max = referencias["steadycom"]["mu_max"]

    resultados = {}

    for nombre, mu in [
        ("inferior", mu_max - abs_tol),
        ("superior", mu_max + abs_tol)
    ]:

        gm, X, V = _modelo_base(com, medio)

        _fijar_crecimiento(gm, V, X, com, mu)

        status = _optimizar(
            gm,
            mostrar_log=False
        )

        resultados[nombre] = {
            "mu": mu,
            "factible": status in (GRB.OPTIMAL, GRB.SUBOPTIMAL),
            "status": status
        }

        gm.dispose()

    return resultados


# ============================================================
# REFERENCIAS DE FLUJO INDIVIDUALES
# ============================================================

def preparar_referencias_moma(referencias, com):
    """
    Prepara las referencias FBA individuales de cada organismo.
    Convierte los identificadores de reacción individuales a los identificadores correspondientes en la comunidad.
    """

    refs = {}

    for org in com.organisms:

        if org not in referencias["fba"]:
            raise ValueError(
                f"No existe una referencia FBA para '{org}'."
            )

        flujos = referencias["fba"][org]["flujos"]

        refs[org] = {}

        for rxn_id, flujo in flujos.items():

            clave = (org, rxn_id)

            if clave not in com.reaction_map:
                continue

            rxn_com = com.reaction_map[clave]

            refs[org][rxn_com] = float(flujo)

    return refs


# ============================================================
# REFERENCIA DE ABUNDANCIAS DE LOS RESIDENTES
# ============================================================

def referencia_abundancias_residentes(
    abundancias,
    residentes
):
    """
    Normaliza las abundancias de SteadyCom considerando
    únicamente los organismos residentes.

    Si no existen residentes, retorna un diccionario vacío.
    """

    if not residentes:
        return {}

    total = sum(
        abundancias.get(org, 0)
        for org in residentes
    )

    if total <= 0:
        raise ValueError(
            "La abundancia total de los residentes debe ser positiva."
        )

    return {
        org: abundancias.get(org, 0) / total
        for org in residentes
    }



# ============================================================
# CLASE DEL PROBLEMA MOMA
# ============================================================

class ProblemaInercia:

    def __init__(
        self,
        com,
        medio,
        refs,
        residentes,
        invasores,
        X_ref=None,
        pesos="norma",
        X_ref_org=1.0,
        refs_absolutas=None
    ):

        self.com = com
        self.medio = medio
        self.refs = refs
        self.residentes = list(residentes)
        self.invasores = list(invasores)
        self.pesos_tipo = pesos
        self.X_ref_org = X_ref_org

        # ----------------------------------------------------
        # Validar partición de organismos
        # ----------------------------------------------------

        organismos = set(com.organisms.keys())
        particion = set(self.residentes) | set(self.invasores)

        if particion != organismos:
            raise ValueError(
                "Residentes e invasores deben particionar "
                "exactamente los organismos de la comunidad."
            )

        if set(self.residentes) & set(self.invasores):
            raise ValueError(
                "Un organismo no puede ser residente e invasor."
            )

        if not self.invasores:
            raise ValueError(
                "Debe existir al menos un invasor."
            )

        if pesos not in PESOS_VALIDOS:
            raise ValueError(
                f"Tipo de pesos inválido. Opciones: "
                f"{PESOS_VALIDOS}"
            )

        # ----------------------------------------------------
        # Abundancias de referencia de los residentes
        # ----------------------------------------------------

        if X_ref is None:
            X_ref = {}

        if self.residentes:

            suma_ref = sum(
                X_ref[org]
                for org in self.residentes
            )

            if suma_ref <= 0:
                raise ValueError(
                    "La suma de abundancias residentes "
                    "debe ser positiva."
                )

            self.X_ref = {
                org: X_ref[org] / suma_ref
                for org in self.residentes
            }

        else:
            self.X_ref = {}

        self.refs_absolutas = refs_absolutas or {}

        # ----------------------------------------------------
        # Construcción del modelo base
        # ----------------------------------------------------

        self.gm, self.X, self.V = _modelo_base(
            com,
            medio
        )

        # Restricciones de crecimiento que se actualizarán
        # para cada valor de mu en el barrido.
        self.restricciones_crecimiento = {}
        
        # ----------------------------------------------------
        # Reacciones de cada organismo
        # ----------------------------------------------------

        self.reacciones = {
            org: list(refs[org].keys())
            for org in com.organisms
        }

        # ----------------------------------------------------
        # Pesos de cada organismo
        # ----------------------------------------------------

        self.w = {}

        for org in com.organisms:

            if pesos == "norma":

                norma = sum(
                    valor ** 2
                    for valor in refs[org].values()
                ) ** 0.5

                self.w[org] = 1.0 / max(
                    norma,
                    1e-12
                )

            else:
                self.w[org] = 1.0


        # ----------------------------------------------------
        # Función objetivo de inercia
        # ----------------------------------------------------

        self.costo_residentes = gp.QuadExpr()
        self.costo_invasores = gp.QuadExpr()

        self.d = {}

        # Residentes
        for org in self.residentes:

            for rxn_com in self.reacciones[org]:

                if org in self.refs_absolutas:

                    flujo_ref = (
                        self.refs_absolutas[org][rxn_com]
                    )

                else:

                    flujo_ref = (
                        self.X_ref[org]
                        * refs[org][rxn_com]
                    )

                # Variable auxiliar de desviación ponderada.
                d = self.gm.addVar(
                    lb=-GRB.INFINITY,
                    ub=GRB.INFINITY,
                    name=f"d_{org}_{rxn_com}"
                )

                self.d[(org, rxn_com)] = d

                self.gm.addConstr(
                    d == math.sqrt(self.w[org]) * (
                        self.V[rxn_com] - flujo_ref
                    ),
                    name=f"desviacion_{org}_{rxn_com}"
                )

                self.costo_residentes += d * d

        # Invasores
        for org in self.invasores:

            for rxn_com in self.reacciones[org]:

                flujo_ref = (
                    refs[org][rxn_com]
                    * self.X_ref_org
                )

                # Variable auxiliar de desviación ponderada.
                d = self.gm.addVar(
                    lb=-GRB.INFINITY,
                    ub=GRB.INFINITY,
                    name=f"d_{org}_{rxn_com}"
                )

                self.d[(org, rxn_com)] = d

                self.gm.addConstr(
                    d == math.sqrt(self.w[org]) * (
                        self.V[rxn_com] - flujo_ref
                    ),
                    name=f"desviacion_{org}_{rxn_com}"
                )

                self.costo_invasores += d * d

        # Costo total.
        self.costo_total = (
            self.costo_residentes
            + self.costo_invasores
        )

        self.gm.setObjective(
            self.costo_total,
            GRB.MINIMIZE
        )


        # Resultados de la primera optimización.
        self.mu_opt = None
        self.z_opt = None
        self.status_opt = None
        self.solucion_inicial = None

        self.gm.update()

    # ========================================================
    # ETAPA 1: MINIMIZACIÓN DE INERCIA
    # ========================================================

    def resolver(
        self,
        mu,
        tiempo_limite=600,
        mostrar_log=False
    ):
        """
        Resuelve el problema de mínima inercia MOMA
        para un crecimiento comunitario fijo.

        Utiliza distintas configuraciones numéricas
        hasta encontrar una solución óptima y factible.
        """

        import math
        import time

        gm = self.gm

        inicio = time.perf_counter()

        mu = float(mu)

        if not math.isfinite(mu) or mu < 0:
            raise ValueError("mu debe ser finito y no negativo.")

        # ====================================================
        # 1. Reiniciar estado de la solución anterior
        # ====================================================

        self.z_opt = None
        self.mu_opt = mu
        self.status_opt = None
        self.solucion_inicial = None

        # ====================================================
        # 2. Fijar crecimiento comunitario
        # ====================================================

        # Eliminar las restricciones de crecimiento anteriores.
        if hasattr(self, "_restricciones_mu"):

            for restriccion in self._restricciones_mu:
                gm.remove(restriccion)

        gm.update()

        # Incorporar las restricciones para el nuevo mu.
        self._restricciones_mu = _fijar_crecimiento(
            gm,
            self.V,
            self.X,
            self.com,
            mu
        )

        gm.setObjective(
            self.costo_total,
            GRB.MINIMIZE
        )

        gm.update()

        # ====================================================
        # 3. Configuración numérica
        # ====================================================

        parametros = {
            "NonConvex": 0,
            "NumericFocus": 3,
            "ScaleFlag": 2,
            "Aggregate": 0,
            "DualReductions": 0,
            "BarHomogeneous": 1,
            "BarConvTol": 1e-9,
            "FeasibilityTol": 1e-8,
            "OptimalityTol": 1e-8,
            "OutputFlag": int(mostrar_log)
        }

        for nombre, valor in parametros.items():
            gm.setParam(nombre, valor)

        configuraciones = [
            {
                "nombre": "Simplex primal",
                "Method": 0,
                "Presolve": -1
            },
            {
                "nombre": "Barrera",
                "Method": 2,
                "Presolve": -1
            },
            {
                "nombre": "Simplex sin presolve",
                "Method": 0,
                "Presolve": 0
            }
        ]

        tol_factibilidad = 1e-6

        diagnosticos = []

        mejor = None

        status = None

        # ====================================================
        # 4. Intentar resolver el QP
        # ====================================================

        for config in configuraciones:

            restante = (
                tiempo_limite
                - (time.perf_counter() - inicio)
            )

            if restante <= 0:
                break

            gm.Params.TimeLimit = restante

            gm.Params.Method = config["Method"]
            gm.Params.Presolve = config["Presolve"]

            # Evitar reutilizar una solución problemática.
            gm.reset()

            gm.optimize()

            status = int(gm.Status)

            if gm.SolCount == 0:

                diagnosticos.append({
                    "metodo": config["nombre"],
                    "status": status,
                    "factible": False
                })

                continue

            # -----------------------------------------------
            # Evaluar calidad numérica
            # -----------------------------------------------

            violacion = float(gm.ConstrVio)
            residuo = float(gm.ConstrResidual)
            violacion_cotas = float(gm.BoundVio)

            calidad = max(
                violacion,
                residuo,
                violacion_cotas
            )

            costo_residentes = float(
                self.costo_residentes.getValue()
            )

            costo_invasores = float(
                self.costo_invasores.getValue()
            )

            costo_total = float(
                self.costo_total.getValue()
            )

            factible = (
                calidad <= tol_factibilidad
                and math.isfinite(costo_total)
            )

            diagnosticos.append({
                "metodo": config["nombre"],
                "status": status,
                "factible": factible,
                "costo": costo_total,
                "violacion": violacion,
                "residuo": residuo,
                "violacion_cotas": violacion_cotas
            })

            if mostrar_log:

                print(
                    f"mu={mu:.6f} | "
                    f"{config['nombre']} | "
                    f"status={status} | "
                    f"calidad={calidad:.3e}"
                )

            if not factible:
                continue

            if status not in (
                GRB.OPTIMAL,
                GRB.SUBOPTIMAL
            ):
                continue

            # -----------------------------------------------
            # Guardar solución validada
            # -----------------------------------------------

            solucion = {

                "status": status,

                "factible": True,

                "optimo": status == GRB.OPTIMAL,

                "objetivo": costo_total,

                "cost_residentes": costo_residentes,

                "cost_invasores": costo_invasores,

                "cost_total": costo_total,

                "abundancias": {
                    org: float(x.X)
                    for org, x in self.X.items()
                },

                "flujos": {
                    rxn: float(v.X)
                    for rxn, v in self.V.items()
                },

                "solucion": {
                    var.VarName: float(var.X)
                    for var in gm.getVars()
                },

                "metodo": config["nombre"],

                "violacion": violacion,

                "residuo": residuo,

                "violacion_cotas": violacion_cotas
            }

            # Priorizar una solución óptima y validada.
            if status == GRB.OPTIMAL:

                mejor = solucion
                break

            # Conservar el mejor subóptimo como respaldo.
            if (
                mejor is None
                or costo_total < mejor["cost_total"]
            ):
                mejor = solucion

        # ====================================================
        # 5. Restaurar configuración de presolve
        # ====================================================

        gm.Params.Presolve = -1

        tiempo = time.perf_counter() - inicio

        # ====================================================
        # 6. Caso sin solución factible validada
        # ====================================================

        if mejor is None:

            self.status_opt = status

            return {
                "mu": mu,
                "status": status,
                "factible": False,
                "optimo": False,
                "objetivo": None,
                "cost_residentes": None,
                "cost_invasores": None,
                "cost_total": None,
                "abundancias": None,
                "flujos": None,
                "tiempo": tiempo,
                "diagnosticos": diagnosticos
            }

        # ====================================================
        # 7. Guardar solución de referencia para los rangos
        # ====================================================

        self.status_opt = mejor["status"]

        self.solucion_inicial = mejor["solucion"]

        if mejor["optimo"]:
            self.z_opt = mejor["cost_total"]

        mejor["mu"] = mu
        mejor["tiempo"] = tiempo
        mejor["diagnosticos"] = diagnosticos

        return mejor


    # ========================================================
    # ETAPA 2: RANGOS DE ABUNDANCIAS
    # ========================================================


    def calcular_rangos(
        self,
        tolerancia_rel=1e-3,
        tolerancia_abs=1e-7,
        tiempo_limite=600,
        mostrar_log=False,
        tolerancia_x=1e-4,
        max_iters=30
    ):
        """
        Calcula los rangos de abundancia compatibles con
        el costo mínimo de MOMA a crecimiento fijo.

        Utiliza búsqueda binaria mediante QP convexos,
        evitando restricciones cuadráticas.

        Los extremos se aproximan con una precisión
        definida por tolerancia_x.
        """

        import math

        gm = self.gm

        # ====================================================
        # 1. Validaciones iniciales
        # ====================================================

        if self.z_opt is None:
            return None

        if self.status_opt != GRB.OPTIMAL:
            return None

        if tolerancia_rel < 0 or tolerancia_abs < 0:
            raise ValueError(
                "Las tolerancias deben ser no negativas."
            )

        if tolerancia_x <= 0 or max_iters <= 0:
            raise ValueError(
                "tolerancia_x y max_iters deben ser positivos."
            )

        gm.update()

        if gm.NumQConstrs > 0:
            raise RuntimeError(
                "El modelo contiene restricciones cuadráticas. "
                "La búsqueda requiere un QP con restricciones "
                "lineales."
            )

        organismos = list(self.com.organisms)

        tol_factibilidad = 1e-6

        # ====================================================
        # 2. Configuración del solver
        # ====================================================

        parametros = {
            "NonConvex": 0,
            "Method": 0,
            "NumericFocus": 3,
            "ScaleFlag": 2,
            "Aggregate": 0,
            "DualReductions": 0,
            "BarHomogeneous": 1,
            "BarConvTol": 1e-9,
            "FeasibilityTol": 1e-8,
            "OptimalityTol": 1e-8,
            "TimeLimit": tiempo_limite,
            "OutputFlag": int(mostrar_log)
        }

        parametros_originales = {
            nombre: gm.getParamInfo(nombre)[2]
            for nombre in parametros
        }

        cotas_originales = {
            org: (
                float(self.X[org].LB),
                float(self.X[org].UB)
            )
            for org in organismos
        }

        rangos = {}

        # ====================================================
        # 3. Resolver y validar un QP
        # ====================================================

        def resolver_qp():

            diagnosticos = []

            # Intentar simplex primal y luego barrera.
            for metodo in (0, 2):

                gm.Params.Method = metodo

                gm.optimize()

                status = int(gm.Status)

                if status == GRB.INFEASIBLE:
                    return {
                        "estado": "infactible",
                        "status": status,
                        "metodo": metodo,
                        "costo": None,
                        "abundancias": None
                    }

                if gm.SolCount == 0:

                    diagnosticos.append(
                        f"Method={metodo}, status={status}, "
                        "sin solución"
                    )

                    continue

                costo = float(
                    self.costo_total.getValue()
                )

                violacion = float(gm.ConstrVio)
                residuo = float(gm.ConstrResidual)
                violacion_cotas = float(gm.BoundVio)

                calidad = max(
                    violacion,
                    residuo,
                    violacion_cotas
                )

                if (
                    status == GRB.OPTIMAL
                    and math.isfinite(costo)
                    and calidad <= tol_factibilidad
                ):

                    return {
                        "estado": "optimo",
                        "status": status,
                        "metodo": metodo,
                        "costo": costo,
                        "violacion": violacion,
                        "residuo": residuo,
                        "violacion_cotas": violacion_cotas,
                        "abundancias": {
                            org: float(self.X[org].X)
                            for org in organismos
                        }
                    }

                diagnosticos.append(
                    f"Method={metodo}, "
                    f"status={status}, "
                    f"violacion={violacion:.3e}, "
                    f"residuo={residuo:.3e}, "
                    f"violacion_cotas="
                    f"{violacion_cotas:.3e}"
                )

            # No confundir un error numérico
            # con una solución infactible.
            return {
                "estado": "error",
                "status": int(gm.Status),
                "mensaje": " | ".join(diagnosticos),
                "costo": None,
                "abundancias": None
            }

        # ====================================================
        # 4. Evaluar una abundancia candidata
        # ====================================================

        def evaluar_abundancia(org, valor, limite_costo):

            x = self.X[org]

            lb, ub = cotas_originales[org]

            try:

                # Fijar abundancia temporalmente.
                x.LB = float(valor)
                x.UB = float(valor)

                gm.update()

                solucion = resolver_qp()

                if solucion["estado"] == "infactible":

                    solucion["admisible"] = False

                    return solucion

                if solucion["estado"] == "error":

                    raise RuntimeError(
                        f"Error numérico para {org}, "
                        f"X={valor:.8f}: "
                        f"{solucion['mensaje']}"
                    )

                solucion["admisible"] = (
                    solucion["costo"] <= limite_costo
                )

                return solucion

            finally:

                # Restaurar siempre las cotas.
                x.LB = lb
                x.UB = ub

                gm.update()

        # ====================================================
        # 5. Búsqueda binaria de un extremo
        # ====================================================

        def buscar_extremo(
            org,
            extremo,
            solucion_base,
            limite_costo
        ):

            lb, ub = cotas_originales[org]

            x_opt = solucion_base["abundancias"][org]

            # Punto interior conocido y factible.
            interior = float(x_opt)

            exterior = (
                lb if extremo == "min" else ub
            )

            mejor_solucion = solucion_base

            # Evaluar primero el extremo de la caja.
            prueba = evaluar_abundancia(
                org,
                exterior,
                limite_costo
            )

            if prueba["admisible"]:

                return {
                    "valor": prueba["abundancias"][org],
                    "solucion": prueba,
                    "iteraciones": 0,
                    "error": 0.0,
                    "convergencia": True,
                    "mensaje": None
                }

            # Búsqueda binaria.
            iteraciones = 0
            mensaje = None

            while (
                abs(exterior - interior) > tolerancia_x
                and iteraciones < max_iters
            ):

                candidato = (
                    interior + exterior
                ) / 2.0

                try:

                    prueba = evaluar_abundancia(
                        org,
                        candidato,
                        limite_costo
                    )

                except RuntimeError as e:

                    mensaje = str(e)

                    break

                iteraciones += 1

                if prueba["admisible"]:

                    interior = candidato

                    mejor_solucion = prueba

                else:

                    exterior = candidato

            error = abs(exterior - interior)

            convergencia = (
                error <= tolerancia_x
                and mensaje is None
            )

            return {
                "valor": (
                    mejor_solucion["abundancias"][org]
                ),
                "solucion": mejor_solucion,
                "iteraciones": iteraciones,
                "error": error,
                "convergencia": convergencia,
                "mensaje": mensaje
            }

        # ====================================================
        # 6. Calcular los rangos
        # ====================================================

        try:

            for nombre, valor in parametros.items():

                gm.setParam(nombre, valor)

            gm.setObjective(
                self.costo_total,
                GRB.MINIMIZE
            )

            # Resolver nuevamente el QP base para utilizar
            # un óptimo validado con la misma configuración
            # numérica de la búsqueda.
            solucion_base = resolver_qp()

            if solucion_base["estado"] != "optimo":

                raise RuntimeError(
                    "No se pudo validar el óptimo base: "
                    f"{solucion_base}"
                )

            z_opt = solucion_base["costo"]

            tolerancia = max(
                tolerancia_abs,
                tolerancia_rel * abs(z_opt)
            )

            limite_costo = z_opt + tolerancia

            print("\n" + "=" * 60)
            print("RANGOS MOMA MEDIANTE QP")
            print("=" * 60)

            print(f"Costo original: {self.z_opt:.10f}")
            print(f"Costo validado: {z_opt:.10f}")
            print(f"Tolerancia: {tolerancia:.10f}")
            print(f"Costo máximo: {limite_costo:.10f}")

            for org in organismos:

                rangos[org] = {
                    "costo_base": z_opt,
                    "limite_costo": limite_costo
                }

                for extremo in ("min", "max"):

                    rango = rangos[org]

                    # Inicializar resultados.
                    rango[extremo] = None
                    rango[f"{extremo}_aproximado"] = None
                    rango[f"status_{extremo}"] = None
                    rango[f"optimo_{extremo}"] = False
                    rango[f"solucion_{extremo}"] = None
                    rango[f"convergencia_{extremo}"] = False
                    rango[f"mensaje_{extremo}"] = None

                    try:

                        resultado = buscar_extremo(
                            org,
                            extremo,
                            solucion_base,
                            limite_costo
                        )

                        sol = resultado["solucion"]

                        valor = resultado["valor"]

                        convergencia = (
                            resultado["convergencia"]
                        )

                        # Guardar el extremo solo si la
                        # búsqueda alcanzó la precisión.
                        if convergencia:

                            rango[extremo] = float(valor)

                        else:

                            rango[
                                f"{extremo}_aproximado"
                            ] = float(valor)

                        rango[f"status_{extremo}"] = (
                            sol["status"]
                        )

                        rango[f"convergencia_{extremo}"] = (
                            convergencia
                        )

                        rango[f"solucion_{extremo}"] = (
                            sol["abundancias"]
                        )

                        rango[f"costo_{extremo}"] = (
                            sol["costo"]
                        )

                        rango[f"violacion_{extremo}"] = (
                            sol["violacion"]
                        )

                        rango[f"residuo_{extremo}"] = (
                            sol["residuo"]
                        )

                        rango[
                            f"violacion_cotas_{extremo}"
                        ] = sol["violacion_cotas"]

                        rango[f"exceso_costo_{extremo}"] = (
                            max(
                                0.0,
                                sol["costo"] - limite_costo
                            )
                        )

                        rango[f"error_{extremo}"] = (
                            resultado["error"]
                        )

                        rango[f"iteraciones_{extremo}"] = (
                            resultado["iteraciones"]
                        )

                        rango[f"mensaje_{extremo}"] = (
                            resultado["mensaje"]
                        )

                        print(
                            f"{org:25s} | "
                            f"{extremo:3s} = {valor:.6f} | "
                            f"error={resultado['error']:.2e} | "
                            f"convergencia={convergencia}"
                        )

                    except RuntimeError as e:

                        rango[f"mensaje_{extremo}"] = str(e)

                        print(
                            f"{org} | {extremo} | {e}"
                        )

        finally:

            # =================================================
            # 7. Restaurar el modelo
            # =================================================

            for org, (lb, ub) in cotas_originales.items():

                self.X[org].LB = lb
                self.X[org].UB = ub

            gm.setObjective(
                self.costo_total,
                GRB.MINIMIZE
            )

            for nombre, valor in parametros_originales.items():

                gm.setParam(nombre, valor)

            gm.update()

        return rangos



    def cerrar(self):
        """Libera los recursos del modelo de Gurobi."""

        if self.gm is not None:

            self.gm.dispose()
            self.gm = None


# ============================================================
# BARRIDO MOMA
# ============================================================
def barrido_moma(
    referencias,
    medio,
    alphas,
    residentes,
    invasores,
    X_ref=None,
    pesos="norma",
    abs_tol=1e-5,
    max_iters=60,
    tiempo_limite=600,
    mostrar_log=False,
    tolerancia_rel=1e-6,
    tolerancia_abs=1e-7
):
    """
    Resuelve Community MOMA en dos etapas:

    1. Minimiza la inercia metabólica y obtiene el crecimiento comunitario asociado.
    2. Fija el crecimiento y restringe el costo de inercia para obtener los rangos de abundancia.

    Compara los rangos de MOMA y SteadyCom al mismo mu.
    """

    steadycom_ref = referencias["steadycom"]

    com = steadycom_ref["comunidad"]

    mu_steadycom = float(
        steadycom_ref["mu_max"]
    )

    abundancias_steadycom = steadycom_ref.get(
        "abundancias",
        {}
    )

    residentes = list(residentes)
    invasores = list(invasores)

    # --------------------------------------------------------
    # Validar grupos
    # --------------------------------------------------------

    if not invasores:
        raise ValueError(
            "Debe especificarse al menos un organismo invasor."
        )

    if set(residentes) & set(invasores):
        raise ValueError(
            "Los grupos de residentes e invasores "
            "deben ser disjuntos."
        )

    if set(residentes) | set(invasores) != set(com.organisms):

        raise ValueError(
            "La unión de residentes e invasores debe "
            "contener exactamente todos los organismos "
            "de la comunidad."
        )

    # --------------------------------------------------------
    # 1. Referencias metabólicas individuales
    # --------------------------------------------------------

    refs_moma = preparar_referencias_moma(
        referencias,
        com
    )

    referencia_residentes = None
    flujos_residentes = None

    refs_absolutas = {}

    # --------------------------------------------------------
    # 2. Referencia del consorcio residente
    # --------------------------------------------------------

    if residentes:

        modelos_residentes = {
            org: referencias["modelos"][org]
            for org in residentes
        }

        # Adaptar el medio al consorcio residente.
        medio_residentes = adaptar_medio_comunidad(
            modelos_residentes,
            medio
        )

        referencia_residentes = (
            calcular_referencia_comunitaria(
                modelos=modelos_residentes,
                medio=medio_residentes,
                abs_tol=abs_tol,
                max_iters=max_iters
            )
        )

        X_steadycom = (
            referencia_residentes["abundancias"].copy()
        )

        if X_ref is not None:

            if set(X_ref) != set(residentes):
                raise ValueError(
                    "X_ref debe contener exactamente "
                    "los organismos residentes."
                )

            if any(
                abs(X_ref[org] - X_steadycom[org]) > 1e-6
                for org in residentes
            ):
                raise ValueError(
                    "X_ref manual difiere de la solución "
                    "de SteadyCom residente."
                )

        X_ref = X_steadycom

        # ----------------------------------------------------
        # 3. Extraer flujos de SteadyCom residente
        # ----------------------------------------------------

        flujos_residentes = (
            extraer_flujos_comunitarios(
                referencia_residentes
            )
        )

        # ----------------------------------------------------
        # 4. Sustituir referencias de residentes
        # ----------------------------------------------------

        for org in residentes:

            refs_absolutas[org] = {}

            if X_ref[org] > 1e-9:

                refs_moma[org] = {}

                for rid, flujo in (
                    flujos_residentes[
                        "flujos_especificos"
                    ][org].items()
                ):

                    clave = (org, rid)

                    if clave not in com.reaction_map:
                        continue

                    rid_com = com.reaction_map[clave]

                    refs_moma[org][rid_com] = float(flujo)

            elif pesos == "norma":

                raise ValueError(
                    f"El residente {org} tiene abundancia "
                    "de referencia nula. Su norma de flujo "
                    "específico no está definida. "
                    "Utilizar pesos='uno' o revisar "
                    "la referencia residente."
                )

            else:

                refs_moma[org] = {}

                for rid in (
                    flujos_residentes[
                        "flujos_absolutos"
                    ][org]
                ):

                    clave = (org, rid)

                    if clave not in com.reaction_map:
                        continue

                    rid_com = com.reaction_map[clave]

                    refs_moma[org][rid_com] = 0.0

            # Flujos comunitarios de referencia.
            for rid, flujo in (
                flujos_residentes[
                    "flujos_absolutos"
                ][org].items()
            ):

                clave = (org, rid)

                if clave not in com.reaction_map:
                    continue

                rid_com = com.reaction_map[clave]

                refs_absolutas[org][rid_com] = float(flujo)

    else:

        X_ref = {}

    
    # --------------------------------------------------------
    # 5. Construcción del problema de inercia
    # --------------------------------------------------------

    mu_techo = mu_steadycom

    problema = ProblemaInercia(
        com=com,
        medio=medio,
        refs=refs_moma,
        X_ref=X_ref,
        residentes=residentes,
        invasores=invasores,
        pesos=pesos,
        refs_absolutas=refs_absolutas
    )

    filas = []

    try:

        # ----------------------------------------------------
        # 6. Barrido de crecimiento comunitario
        # ----------------------------------------------------

        for alpha in alphas:

            alpha = float(alpha)

            if not 0 <= alpha <= 1:
                raise ValueError(
                    f"Alpha fuera del intervalo [0,1]: {alpha}"
                )

            mu = alpha * mu_techo

            # Etapa 1: minimizar inercia a mu fijo.
            resultado = problema.resolver(
                mu=mu,
                tiempo_limite=tiempo_limite,
                mostrar_log=mostrar_log
            )

            rangos_moma = None

            # Etapa 2: calcular rangos compatibles
            # con el costo óptimo de MOMA.
            if resultado["optimo"]:

                rangos_moma = problema.calcular_rangos(
                    tolerancia_rel=tolerancia_rel,
                    tolerancia_abs=tolerancia_abs,
                    tiempo_limite=tiempo_limite,
                    mostrar_log=mostrar_log
                )

            # SteadyCom a exactamente el mismo mu.
            rangos_steadycom = steadycom_rangos_mu_fijo(
                comunidad=com,
                medio=medio,
                mu=mu
            )

            # ------------------------------------------------
            # Guardar resultados
            # ------------------------------------------------

            fila = {
                "alpha": alpha,
                "mu": mu,
                "status": resultado["status"],
                "factible": resultado["factible"],
                "optimo": resultado["optimo"],
                "objetivo": resultado["objetivo"],
                "cost_residentes": resultado["cost_residentes"],
                "cost_invasores": resultado["cost_invasores"],
                "cost_total": resultado["cost_total"],
                "abundancias": resultado["abundancias"],
                "rangos_moma": rangos_moma,
                "rangos_steadycom": rangos_steadycom,
                "flujos": resultado["flujos"],
                "tiempo": resultado["tiempo"]
            }

            filas.append(fila)

            print(
                f"alpha={alpha:.3f} | "
                f"mu={mu:.6f} | "
                f"status={resultado['status']}"
            )

    finally:

        pesos_finales = problema.w.copy()

        problema.cerrar()


    # --------------------------------------------------------
    # Resultado final
    # --------------------------------------------------------

    return {
        "mu_steadycom": mu_steadycom,
        "mu_techo": mu_techo,
        "abundancias_steadycom": abundancias_steadycom,
        "abundancias_referencia_residentes": X_ref,
        "residentes": residentes,
        "invasores": invasores,
        "filas": filas,
        "comunidad": com,
        "referencias": referencias,
        "refs_moma": refs_moma,
        "refs_absolutas": refs_absolutas,
        "pesos": pesos_finales,
        "steadycom_residentes": referencia_residentes,
        "flujos_residentes": flujos_residentes
    }
