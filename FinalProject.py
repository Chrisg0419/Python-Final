import argparse
import math
from dataclasses import dataclass, replace

import numpy as np
import matplotlib.pyplot as plt


#Circuit values and input validation

@dataclass(frozen=True)
class Circuit:
    R1: float = 20.0       #ohms
    L1: float = 0.1        #henries
    C1: float = 0.00001    #farads
    R2: float = 10.0
    L2: float = 0.05
    C2: float = 0.00002
    k: float = 0.5         #coupling coefficient

    #Check that parameters are valid
    def __post_init__(self):
        for name in ("R1", "L1", "C1", "R2", "L2", "C2"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a finite positive number.")
        #Coupling coefficient of 1 would make inductance matrix singular
        if not math.isfinite(self.k) or not 0 <= self.k < 1:
            raise ValueError("Coupling coefficient k must satisfy 0 <= k < 1.")


DEFAULT_CIRCUIT = Circuit()
DEFAULT_INITIAL = (5.0, 0.0, 0.0, 0.0)  #V1, V2, I1, I2
DEFAULT_DURATION = 0.1
DEFAULT_DT = 0.00001


#Coupled differential equations
#M = k * sqrt(L1 * L2)
#dV1/dt = I1 / C1
#dV2/dt = I2 / C2
#L1*dI1/dt + M*dI2/dt = -R1*I1 - V1
#M*dI1/dt + L2*dI2/dt = -R2*I2 - V2

def make_derivatives(circuit):
    R1, L1, C1 = circuit.R1, circuit.L1, circuit.C1
    R2, L2, C2 = circuit.R2, circuit.L2, circuit.C2
    #Calculate mutual inductance
    M = circuit.k * math.sqrt(L1 * L2)
    #Determinant of coupled inductance matrix
    determinant = L1 * L2 - M**2

    def derivatives(state):
        V1, V2, I1, I2 = state
        b1 = -R1 * I1 - V1
        b2 = -R2 * I2 - V2

        dV1 = I1 / C1
        dV2 = I2 / C2
        dI1 = (L2 * b1 - M * b2) / determinant
        dI2 = (L1 * b2 - M * b1) / determinant

        #Return derivatives in state variable order
        return np.array([dV1, dV2, dI1, dI2])

    return derivatives


#Numerical integration

def number_of_steps(duration, requested_dt):
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Simulation duration must be finite and positive.")
    if not math.isfinite(requested_dt) or requested_dt <= 0:
        raise ValueError("Requested time step must be finite and positive.")

    #At least 1000 integration steps w/ both endpoints included
    #Adjust dt so the final point is exactly the set duration
    return max(1000, math.ceil(duration / requested_dt))


#Estimate next state using current slope and time step
def euler_step(f, state, dt):
    return state + dt * f(state)

#Calculate slope at beginning of time step
#Calculate midpoints using previous K's
def rk4_step(f, state, dt):
    K1 = f(state)
    K2 = f(state + dt * K1 / 2)
    K3 = f(state + dt * K2 / 2)
    K4 = f(state + dt * K3)

    #Weighted average of the four slopes
    return state + dt * (K1 + 2 * K2 + 2 * K3 + K4) / 6


def simulate(circuit, initial, duration, steps, method):
    #Return five arrays: time, V1, V2, I1, and I2
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Simulation duration must be finite and positive.")
    if not isinstance(steps, (int, np.integer)) or steps < 1000:
        raise ValueError("At least 1000 integer time steps are required.")

    initial = np.asarray(initial, dtype=float)
    if initial.shape != (4,) or not np.all(np.isfinite(initial)):
        raise ValueError("Enter four finite initial values: V1, V2, I1, I2.")

    #Select method
    if method == "Euler":
        step = euler_step
    elif method == "RK4":
        step = rk4_step
    else:
        raise ValueError("Method must be Euler or RK4.")

    #Calculate actual time step
    dt = duration / steps
    #Make time array
    time = np.linspace(0.0, duration, steps + 1)
    #Store V1, V2, I1, and I2 at each time point
    states = np.zeros((steps + 1, 4))
    states[0] = initial
    f = make_derivatives(circuit)

    try:
        #Numerical overflow and invalid calculations
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            #Calculate next state at each time step
            for j in range(steps):
                states[j + 1] = step(f, states[j], dt)
    except FloatingPointError as exc:
        raise ValueError(
            f"{method} became numerically unstable. Try a smaller time step."
        ) from exc

    if not np.all(np.isfinite(states)):
        raise ValueError(f"{method} produced non-finite values. Reduce dt.")

    return time, states[:, 0], states[:, 1], states[:, 2], states[:, 3]


#Linear interpolation

def interpolate(time, values, target_time):
    #Estimate a value between the two nearest calculated time points
    if not math.isfinite(target_time) or not time[0] <= target_time <= time[-1]:
        raise ValueError("Interpolation time must be inside the simulation.")

    if target_time == time[-1]:
        return float(values[-1])

    #Find time point at or before set time
    j = np.searchsorted(time, target_time, side="right") - 1
    fraction = (target_time - time[j]) / (time[j + 1] - time[j])
    #Estimate value using linear interpolation
    return float(values[j] + fraction * (values[j + 1] - values[j]))


#Root finding using bisection

def bisect_zero(time, values, left, right):
    #Find a zero inside sign changing bracket using bisection
    f_left = interpolate(time, values, left)
    f_right = interpolate(time, values, right)

    if f_left == 0:
        return float(left)
    if f_right == 0:
        return float(right)
    if np.sign(f_left) == np.sign(f_right):
        raise ValueError("Bisection requires a sign-changing interval.")

    #Tolerance set based on initial interval
    tolerance = (right - left) * 1e-9
    for _ in range(60):
        middle = (left + right) / 2
        f_middle = interpolate(time, values, middle)

        if f_middle == 0 or right - left <= tolerance:
            return float(middle)

        #Keep half of interval with sign change
        if np.sign(f_middle) == np.sign(f_left):
            left, f_left = middle, f_middle
        else:
            right = middle

    return float((left + right) / 2)


def first_zero_crossing(time, values):
    #Find first actual sign change
    #Return None if no crossing exists
    previous = None

    for j, value in enumerate(values):
        if value == 0:
            continue  #An initial zero or tangency is not a sign change

        if previous is not None:
            if np.sign(values[previous]) != np.sign(value):
                #If calculated sample is exactly zero between signs it is already a root
                if j > previous + 1:
                    return float(time[previous + 1])

                #Find first zero crossing using bisection
                return bisect_zero(time, values, time[previous], time[j])

        previous = j

    return None


#Error analysis using finer RK4 reference

def maximum_errors(result, reference, refinement):
    #Compare both methods at identical time points (not different grids).
    return {
        name: float(np.max(np.abs(coarse - fine[::refinement])))
        for name, coarse, fine in zip(
            ("V1", "V2", "I1", "I2"), result[1:], reference[1:]
        )
    }

def analyze(circuit, initial, duration, steps):
    #Reference dt is ten times smaller bc ten times more steps
    refinement = 10
    euler = simulate(circuit, initial, duration, steps, "Euler")
    rk4 = simulate(circuit, initial, duration, steps, "RK4")
    reference = simulate(
        circuit, initial, duration, steps * refinement, "RK4"
    )

    #Calculate max abs errors
    euler_errors = maximum_errors(euler, reference, refinement)
    rk4_errors = maximum_errors(rk4, reference, refinement)

    return euler, rk4, reference, euler_errors, rk4_errors


def print_results(euler, rk4, reference, euler_errors, rk4_errors, query_time):
    time = rk4[0]
    dt = time[1] - time[0]
    print("\nSIMULATION RESULTS")
    print(f"Duration: {time[-1]:.8g} s")
    print(f"Time steps: {len(time) - 1:,}")
    print(f"Actual dt: {dt:.8g} s")
    print(f"Fine RK4 reference dt: {dt / 10:.8g} s")

    print("\nMaximum absolute error relative to fine RK4")
    print(f"{'Quantity':<15}{'Euler':>16}{'RK4':>16}")
    for key in ("V1", "V2", "I1", "I2"):
        unit = "V" if key.startswith("V") else "A"
        print(f"{key + ' (' + unit + ')':<15}"
              f"{euler_errors[key]:>16.6e}{rk4_errors[key]:>16.6e}")

    roots = {}
    print("\nFirst capacitor-voltage zero crossings (bisection)")
    for name, result in (("Euler", euler), ("RK4", rk4),
                         ("Fine RK4", reference)):
        roots[name] = first_zero_crossing(result[0], result[1])
        secondary_root = first_zero_crossing(result[0], result[2])
        for label, root in (("Primary", roots[name]), ("Secondary", secondary_root)):
            message = "No sign change" if root is None else f"{root:.9f} s"
            print(f"{name:<10} {label:<10} {message}")

    if roots["RK4"] is not None and roots["Fine RK4"] is not None:
        #Compare zero crossing w/ reference
        root_error = abs(roots["RK4"] - roots["Fine RK4"])
        print(f"Primary RK4 zero-crossing error: {root_error:.6e} s")
        print(f"Within one simulation step: {'PASS' if root_error <= dt else 'FAIL'}")

    print(f"\nLinearly interpolated values at t = {query_time:.9g} s")
    print(f"{'Quantity':<15}{'Euler':>16}{'RK4':>16}")
    for j, name in enumerate(("V1 (V)", "V2 (V)", "I1 (A)", "I2 (A)"), 1):
        value_e = interpolate(euler[0], euler[j], query_time)
        value_r = interpolate(rk4[0], rk4[j], query_time)
        print(f"{name:<15}{value_e:>16.8f}{value_r:>16.8f}")


#Graphs comparing methods and transformer coupling

def plot_methods(euler, rk4):
    #Create four plots for V and I
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    titles = ("Primary capacitor voltage", "Secondary capacitor voltage",
              "Primary current", "Secondary current")
    labels = ("V1 (V)", "V2 (V)", "I1 (A)", "I2 (A)")

    for j, ax in enumerate(axes.flat, 1):
        ax.plot(rk4[0], rk4[j], color="tab:blue", label="RK4", linewidth=2)
        ax.plot(euler[0], euler[j], color="tab:red", linestyle="--",
                label="Euler", linewidth=1.1)
        ax.set_title(titles[j - 1])
        ax.set_xlabel("Time (s)")
        ax.set_ylabel(labels[j - 1])
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.suptitle("Transformer-Coupled RLC: Euler vs. RK4")
    fig.tight_layout()
    return fig


def plot_coupling(original, alternate, original_k, alternate_k):
    #Compare secondary response for different k values
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    for ax, j, label, title in (
        (axes[0], 2, "V2 (V)", "Secondary capacitor voltage"),
        (axes[1], 4, "I2 (A)", "Secondary current"),
    ):
        ax.plot(original[0], original[j], label=f"k = {original_k:g}",
                color="tab:blue", linewidth=2)
        ax.plot(alternate[0], alternate[j], label=f"k = {alternate_k:g}",
                color="tab:orange", linestyle="--", linewidth=1.5)
        ax.set_title(title)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.suptitle("Effect of Transformer Coupling (RK4)")
    fig.tight_layout()
    return fig


#Interactive input and simulation

def read_number(prompt, default):
    answer = input(f"{prompt} [{default:g}]: ").strip()
    #Uses default value if user presses Enter
    return float(answer) if answer else default


def get_inputs():
    print("Press Enter to use the proposal's default values.")
    circuit = Circuit(
        R1=read_number("Primary resistance R1 (ohms)", 20.0),
        L1=read_number("Primary inductance L1 (H)", 0.1),
        C1=read_number("Primary capacitance C1 (F)", 0.00001),
        R2=read_number("Secondary resistance R2 (ohms)", 10.0),
        L2=read_number("Secondary inductance L2 (H)", 0.05),
        C2=read_number("Secondary capacitance C2 (F)", 0.00002),
        k=read_number("Coupling coefficient k", 0.5),
    )
    initial = (
        read_number("Initial primary capacitor voltage (V)", 5.0),
        read_number("Initial secondary capacitor voltage (V)", 0.0),
        read_number("Initial primary current (A)", 0.0),
        read_number("Initial secondary current (A)", 0.0),
    )
    duration = read_number("Simulation duration (s)", DEFAULT_DURATION)
    dt = read_number("Requested time step (s)", DEFAULT_DT)
    steps = number_of_steps(duration, dt)

    query = read_number("Time at which to interpolate (s)", duration * 0.12345)
    if not math.isfinite(query) or not 0 <= query <= duration:
        raise ValueError("Interpolation time must be inside the simulation.")

    default_k = 0.8 if circuit.k != 0.8 else 0.5
    alternate_k = read_number("Different coupling coefficient for comparison",
                              default_k)
    #Change k without changing other values
    alternate = replace(circuit, k=alternate_k)
    if alternate.k == circuit.k:
        raise ValueError("Choose a different coupling coefficient to compare.")

    return circuit, initial, duration, steps, query, alternate

def run(demo=False):
    print("TRANSFORMER COUPLED RLC CIRCUIT RESPONSE SIMULATOR\n")
    if demo:
        circuit = DEFAULT_CIRCUIT
        initial = DEFAULT_INITIAL
        duration = DEFAULT_DURATION
        steps = number_of_steps(duration, DEFAULT_DT)
        query = 0.012345
        alternate = replace(circuit, k=0.8)
    else:
        circuit, initial, duration, steps, query, alternate = get_inputs()

    print("\nCalculating Euler, RK4, and fine-step RK4 reference...")
    print(f"Mutual inductance M = {circuit.k * math.sqrt(circuit.L1 * circuit.L2):.8g} H")
    euler, rk4, reference, euler_errors, rk4_errors = analyze(
        circuit, initial, duration, steps
    )
    print_results(euler, rk4, reference, euler_errors, rk4_errors, query)

    if (circuit == DEFAULT_CIRCUIT and tuple(initial) == DEFAULT_INITIAL
            and duration == DEFAULT_DURATION and steps == 10000):
        error = max(rk4_errors["V1"], rk4_errors["V2"])
        print(f"\nProposal benchmark: maximum RK4 capacitor voltage error = "
              f"{error:.6e} V")
        print(f"Below 0.1 V: {'PASS' if error < 0.1 else 'FAIL'}")

    #Only k changes keep every other value and initial condition.
    alternate_result = simulate(alternate, initial, duration, steps, "RK4")
    print(f"\nComparing k = {circuit.k:g} with k = {alternate.k:g}.")
    print("All other circuit and simulation values are unchanged.")
    plot_methods(euler, rk4)
    plot_coupling(rk4, alternate_result, circuit.k, alternate.k)
    plt.show()


#Tests for my seven requirements

def check(condition, message):
    if not condition:
        raise AssertionError(message)
    print("PASS - " + message)


def run_tests():
    print("PROPOSAL REQUIREMENT TESTS\n")
    circuit = DEFAULT_CIRCUIT
    initial = DEFAULT_INITIAL
    duration = DEFAULT_DURATION
    steps = number_of_steps(duration, DEFAULT_DT)
    
    #Requirement 1
    invalid = [(name, value)
               for name in ("R1", "L1", "C1", "R2", "L2", "C2")
               for value in (0, -1, float("nan"), float("inf"))]
    invalid += [("k", value) for value in (-0.1, 1, 1.1, float("nan"), float("inf"))]
    for name, value in invalid:
        try:
            replace(circuit, **{name: value})
        except ValueError:
            continue
        raise AssertionError(f"Invalid input accepted: {name}={value}")
    check(replace(circuit, k=0).k == 0 and replace(circuit, k=0.99).k == 0.99,
          "1. Invalid components/coupling rejected; valid coupling accepted.")

    euler, rk4, reference, euler_errors, rk4_errors = analyze(
        circuit, initial, duration, steps
    )

    #Requirement 2
    check(steps == 10000 and number_of_steps(0.1, 0.01) == 1000
          and all(len(array) == steps + 1 for result in (euler, rk4)
                  for array in result)
          and np.isclose(rk4[0][-1], duration)
          and tuple(x[0] for x in rk4[1:]) == initial,
          "2. Five arrays, 10,000 steps, correct endpoints and initial values.")

    #Requirement 3
    f = make_derivatives(circuit)
    dt = duration / steps
    y0 = np.array(initial)
    check(np.array_equal(euler[0], rk4[0])
          and tuple(x[0] for x in euler[1:]) == initial
          and np.allclose([x[1] for x in euler[1:]], y0 + dt * f(y0))
          and not np.array_equal(euler[1], rk4[1])
          and max(rk4_errors.values()) < max(euler_errors.values()),
          "3. Euler and fourth-order RK4 solve the same coupled equations.")

    #Requirement 4
    figure = plot_methods(euler, rk4)
    check(len(figure.axes) == 4
          and all(ax.get_xlabel() and ax.get_ylabel()
                  and [line.get_label() for line in ax.lines] == ["RK4", "Euler"]
                  for ax in figure.axes),
          "4. Four labeled voltage/current graphs with both methods.")

    #Requirement 5
    voltage_error = max(rk4_errors["V1"], rk4_errors["V2"])
    check(voltage_error < 0.1,
          f"5. Maximum RK4 voltage error {voltage_error:.6e} V < 0.1 V.")

    #Requirement 6
    root = first_zero_crossing(rk4[0], rk4[1])
    fine_root = first_zero_crossing(reference[0], reference[1])
    check(root is not None and fine_root is not None and abs(root - fine_root) <= dt,
          "6. First primary zero crossing agrees within one simulation step.")
    print(f"    RK4: {root:.9f} s; reference: {fine_root:.9f} s; "
          f"error: {abs(root - fine_root):.6e} s.")
    
    #Requirement 7
    alternate = replace(circuit, k=0.8)
    result = simulate(alternate, initial, duration, steps, "RK4")
    uncoupled = simulate(replace(circuit, k=0), initial, duration, steps, "RK4")
    comparison = plot_coupling(rk4, result, circuit.k, alternate.k)
    check(not np.allclose(rk4[2], result[2])
          and not np.allclose(rk4[4], result[4])
          and np.allclose(uncoupled[2], 0) and np.allclose(uncoupled[4], 0)
          and len(comparison.axes) == 2
          and all(len(ax.lines) == 2 for ax in comparison.axes),
          "7. Changing only k changes both secondary curves; k=0 isolates them.")

    #More consistency tests
    t = np.array([0.0, 1.0, 2.0])
    v = np.array([2.0, -2.0, 3.0])
    check(np.isclose(interpolate(t, v, 0.25), 1.0)
          and np.isclose(first_zero_crossing(t, v), 0.5)
          and first_zero_crossing(t, np.array([1.0, 0.0, 1.0])) is None,
          "Additional: interpolation, bisection and no-crossing handling.")
    M = circuit.k * math.sqrt(circuit.L1 * circuit.L2)
    _, V1, V2, I1, I2 = rk4
    energy = (0.5 * circuit.C1 * V1**2 + 0.5 * circuit.C2 * V2**2
              + 0.5 * circuit.L1 * I1**2 + 0.5 * circuit.L2 * I2**2
              + M * I1 * I2)
    check(np.all(np.diff(energy) <= 1e-12) and np.all(energy >= -1e-12),
          "Additional: stored circuit energy is nonnegative and decreases.")

    plt.close("all")
    print("\nAll seven proposal requirements passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--demo", action="store_true")
    mode.add_argument("--test", action="store_true")
    args = parser.parse_args()

    if args.test:
        run_tests()
    else:
        try:
            run(demo=args.demo)
        except ValueError as error:
            parser.exit(1, f"Input or simulation error: {error}\n")
