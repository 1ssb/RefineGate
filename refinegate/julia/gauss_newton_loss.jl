using LinearAlgebra

function refinegate_gauss_newton_loss(
    tree,
    dataset::SymbolicRegression.Dataset{T,L},
    options,
)::L where {T,L}
    candidate = copy(tree)
    prediction, jacobian, complete = SymbolicRegression.eval_grad_tree_array(
        candidate,
        dataset.X,
        options;
        variable=false,
    )
    if !complete
        return L(Inf)
    end

    residual = prediction .- dataset.y
    raw_loss = sum(abs2, residual) / dataset.n
    constants, refs = SymbolicRegression.get_scalar_constants(candidate)
    if isempty(constants)
        return L(raw_loss)
    end

    normal = (jacobian * transpose(jacobian)) / dataset.n
    gradient = (jacobian * residual) / dataset.n
    damping = T(1e-2)
    floor = T(1e-8)
    system = normal + damping * Diagonal(diag(normal)) + floor * I
    step = try
        -(system \ gradient)
    catch
        return L(raw_loss)
    end
    if !all(isfinite, step)
        return L(raw_loss)
    end

    trial_constants = clamp.(constants .+ step, T(-20), T(20))
    SymbolicRegression.set_scalar_constants!(candidate, trial_constants, refs)
    trial_prediction, trial_complete = SymbolicRegression.eval_tree_array(
        candidate,
        dataset.X,
        options,
    )
    if !trial_complete
        return L(raw_loss)
    end
    trial_residual = trial_prediction .- dataset.y
    trial_loss = sum(abs2, trial_residual) / dataset.n
    return L(min(raw_loss, trial_loss))
end