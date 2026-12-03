"""
Este archivo contiene la implementación de SteadyCom adaptada para el proyecto, 
basada en la versión de SteadyCom de reframed (https://github.com/cdanielmachado/reframed.git).

Se han realizado modificaciones para mejorar la compatibilidad con el proyecto y
para facilitar la integración con otras funciones y módulos del proyecto.
Se han modificado las funciones auxiliares para la construcción del problema de optimización,
la búsqueda de la tasa de crecimiento y la verificación de la factibilidad de las soluciones.
Se han agregado comentarios para mejorar la comprensión del código.

Referencia:
Chan, S. H. J., Simons, M. N., & Maranas, C. D. (2017). SteadyCom: Predicting microbial
abundances while ensuring community stability. PLOS Computational Biology, 13 (5),
1-25. https://doi.org/10.1371/journal.pcbi.1005539
"""

from reframed.community.solution import CommunitySolution
from reframed.solvers.solution import Status
from reframed.core.model import ReactionType
from reframed.solvers import solver_instance
from warnings import warn
from gurobipy import GRB
import gurobipy as gp
from math import inf, isinf

def es_intercambio(rid, reaction):
    return (reaction.reaction_type == ReactionType.EXCHANGE or (rid.startswith("EX_") and len(reaction.stoichiometry) == 1))
    

def SteadyCom(
    community,
    constraints=None,
    solver=None,
    *,
    abs_tol=1e-3,
    max_iters=100,
    verbose=False
):
    """
    Implementación de SteadyCom (Chan et al. 2017).
    """

    if solver is None:
        solver = build_problem(community)

    growth_id = community.merged_model.biomass_reaction

    objective = {
        growth_id: 1
    }

    sol = binary_search(
        solver,
        objective,
        minimize=False,
        constraints=constraints,
        abs_tol=abs_tol,
        max_iters=max_iters,
        verbose=verbose
    )

    # Verificar el estado antes de acceder a la solución.
    if sol.status != Status.OPTIMAL or sol.values is None:

        raise RuntimeError(
            f"SteadyCom no encontró una solución óptima. "
            f"Status: {sol.status}. "
            f"Mensaje: {getattr(sol, 'message', None)}"
        )

    mu = sol.values.get(growth_id, None)

    if mu is None or mu <= 1e-10:

        raise RuntimeError(
            "SteadyCom no encontró crecimiento positivo. "
            "Revisar medio, restricciones y factibilidad."
        )

    solution = CommunitySolution(
        community,
        sol.values
    )

    solution.solver = solver

    solution.flujos_comunitarios = dict(sol.values)

    return solution

def build_problem(community, growth=1, bigM=1000):

    solver = solver_instance()
    model = community.merged_model

    # create biomass variables
    for org_id in community.organisms:
        solver.add_variable(f"x_{org_id}", 0, 1)

    # create all community reactions
    for r_id, reaction in model.reactions.items():
        if es_intercambio(r_id, reaction):
            solver.add_variable(r_id, reaction.lb, reaction.ub)
        else:
            lb = -inf if reaction.lb < 0 else 0
            ub = inf if reaction.ub > 0 else 0
            solver.add_variable(r_id, lb, ub)

    solver.update()

    # sum biomass = 1
    solver.add_constraint("abundance", {f"x_{org_id}": 1 for org_id in community.organisms},
                          rhs=1)

    # S.v = 0
    table = model.metabolite_reaction_lookup()
    for m_id in model.metabolites:
        solver.add_constraint(m_id, table[m_id])

    # organism-specific constraints
    for org_id, organism in community.organisms.items():

        for r_id, reaction in organism.reactions.items():
            if (org_id, r_id) not in community.reaction_map:
                continue

            new_id = community.reaction_map[(org_id, r_id)]

            # growth = mu * X
            if r_id == organism.biomass_reaction:
                solver.add_constraint(f"g_{org_id}", {f"x_{org_id}": growth, new_id: -1})
            # lb * X < R < ub * X
            else:
                lb = -bigM if isinf(reaction.lb) else reaction.lb
                ub = bigM if isinf(reaction.ub) else reaction.ub

                if lb != 0:
                    solver.add_constraint(f"lb_{new_id}", {f"x_{org_id}": lb, new_id: -1}, '<', 0)

                if ub != 0:
                    solver.add_constraint(f"ub_{new_id}", {f"x_{org_id}": ub, new_id: -1}, '>', 0)

    solver.update()

    def update_growth(value):
        model = solver.problem

        model.update()

        for x in community.organisms:
            constraint = model.getConstrByName(f"g_{x}")
            variable = model.getVarByName(f"x_{x}")

            if constraint is None:
                raise ValueError(f"No se encontró la restricción g_{x}")

            if variable is None:
                raise ValueError(f"No se encontró la variable x_{x}")

            model.chgCoeff(constraint, variable, value)

        model.update()

    solver.update_growth = update_growth

    return solver



def binary_search(
    solver,
    objective,
    obj_frac=1,
    minimize=False,
    max_iters=100,
    abs_tol=1e-3,
    constraints=None,
    verbose=False
):
    """
    Búsqueda del crecimiento máximo factible.

    Guarda explícitamente la última solución óptima,
    evitando perderla durante la búsqueda.
    """

    def resolver_mu(mu):

        solver.update_growth(float(mu))

        sol = solver.solve(
            objective,
            get_values=True,
            minimize=minimize,
            constraints=constraints
        )

        factible = (
            sol.status == Status.OPTIMAL
            and sol.values is not None
        )

        if verbose:

            print(
                f"mu probado = {mu:.8f} | "
                f"status = {sol.status} | "
                f"factible = {factible}"
            )

        return sol, factible

    # --------------------------------------------------------
    # 1. Verificar factibilidad a crecimiento cero
    # --------------------------------------------------------

    inferior = 0.0

    ultima_solucion, factible = resolver_mu(inferior)

    if not factible:

        raise RuntimeError(
            "SteadyCom no es factible para mu=0. "
            f"Status: {ultima_solucion.status}"
        )

    # --------------------------------------------------------
    # 2. Encontrar una cota superior infactible
    # --------------------------------------------------------

    superior = 1.0

    iteraciones = 0

    while iteraciones < max_iters:

        sol, factible = resolver_mu(superior)

        iteraciones += 1

        if not factible:

            if sol.status != Status.INFEASIBLE:
                raise RuntimeError(
                    f"Estado inesperado para mu={superior}: "
                    f"{sol.status}"
                )

            break

        inferior = superior
        ultima_solucion = sol

        superior *= 2.0

    else:

        raise RuntimeError(
            "No se encontró una cota superior "
            "infactible para el crecimiento."
        )

    # --------------------------------------------------------
    # 3. Búsqueda binaria
    # --------------------------------------------------------

    while (
        superior - inferior > abs_tol
        and iteraciones < max_iters
    ):

        mu = (inferior + superior) / 2.0

        sol, factible = resolver_mu(mu)

        iteraciones += 1

        if factible:

            inferior = mu
            ultima_solucion = sol

        elif sol.status == Status.INFEASIBLE:

            superior = mu

        else:

            raise RuntimeError(
                f"Estado inesperado durante búsqueda binaria. "
                f"mu={mu}, status={sol.status}"
            )

    # --------------------------------------------------------
    # 4. Recuperar solución al crecimiento deseado
    # --------------------------------------------------------

    mu_final = inferior * obj_frac

    if obj_frac != 1:

        sol_final, factible = resolver_mu(mu_final)

        if not factible:

            raise RuntimeError(
                f"No se encontró solución para "
                f"mu={mu_final}."
            )

        return sol_final

    # Restaurar el crecimiento de la última solución factible.
    solver.update_growth(inferior)

    if verbose:

        print(
            f"\nCrecimiento máximo factible: "
            f"{inferior:.8f}"
        )

        print(
            f"Cota superior: {superior:.8f}"
        )

    return ultima_solucion


def steadycom_rangos_mu_fijo(comunidad, medio, mu):
    """
    Calcula el rango factible de abundancias de SteadyCom
    a una tasa de crecimiento comunitario fija.

    No utiliza pFBA ni un objetivo de desempate.
    """

    solver = build_problem(comunidad, growth=float(mu))
    gm = solver.problem

    gm.Params.OutputFlag = 0

    try:
        # Aplicar las mismas restricciones ambientales.
        usados = set()

        for rid in comunidad.merged_model.get_exchange_reactions():

            reaccion = comunidad.merged_model.reactions[rid]
            met_id = next(iter(reaccion.stoichiometry))

            base = met_id[2:] if met_id.startswith("M_") else met_id

            lb, ub = medio.get(base, (0.0, 100.0))

            variable = gm.getVarByName(rid)

            variable.LB = max(float(lb), -100.0)
            variable.UB = min(float(ub), 100.0)

            usados.add(base)

        faltantes = set(medio) - usados

        if faltantes:
            raise ValueError(
                f"Metabolitos no encontrados: {sorted(faltantes)}"
            )

        gm.update()

        rangos = {}

        # Para cada especie, resolver dos problemas lineales.
        for org in comunidad.organisms:

            x = gm.getVarByName(f"x_{org}")

            gm.setObjective(x, GRB.MINIMIZE)
            gm.optimize()

            if gm.Status == GRB.INFEASIBLE:
                return None

            if gm.Status != GRB.OPTIMAL:
                raise RuntimeError(
                    f"Error minimizando {org}: {gm.Status}"
                )

            xmin = float(x.X)

            gm.setObjective(x, GRB.MAXIMIZE)
            gm.optimize()

            if gm.Status != GRB.OPTIMAL:
                raise RuntimeError(
                    f"Error maximizando {org}: {gm.Status}"
                )

            xmax = float(x.X)

            rangos[org] = {
                "min": xmin,
                "max": xmax
            }

        return rangos

    finally:
        gm.dispose()