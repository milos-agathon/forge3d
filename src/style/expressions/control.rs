use super::*;

fn numeric_stops(pairs: &[Value]) -> impl Iterator<Item = (f64, &Value)> {
    pairs
        .chunks_exact(2)
        .filter_map(|pair| Some((pair[0].as_f64()?, &pair[1])))
}

pub(super) fn eval_interpolate(arr: &[Value], ctx: &EvalContext) -> Option<Value> {
    return_if!(arr.len() < 5 => None);

    let interp_type = arr.get(1)?;
    let input_expr = arr.get(2)?;
    let input = dispatch::evaluate_expression(input_expr, ctx)?.as_f64()?;

    let (is_exponential, base) = if let Some(interp_arr) = interp_type.as_array() {
        match interp_arr.first()?.as_str()? {
            "linear" => (false, 1.0),
            "exponential" => (true, interp_arr.get(1)?.as_f64().unwrap_or(1.0)),
            "cubic-bezier" => (false, 1.0),
            _ => (false, 1.0),
        }
    } else {
        (false, 1.0)
    };

    let stops: Vec<_> = numeric_stops(&arr[3..]).collect();
    let (first_stop, first_value) = *stops.first()?;
    let (last_stop, last_value) = *stops.last()?;
    return_if! {
        input <= first_stop => Some(first_value.clone()),
        input >= last_stop => Some(last_value.clone()),
    }

    for i in 0..stops.len() - 1 {
        let (stop_low, val_low) = &stops[i];
        let (stop_high, val_high) = &stops[i + 1];

        if input >= *stop_low && input <= *stop_high {
            let t = if is_exponential && base != 1.0 {
                let range = stop_high - stop_low;
                select_value!(range == 0.0 =>
                    0.0; otherwise (base.powf(input - stop_low) - 1.0) / (base.powf(range) - 1.0))
            } else {
                (input - stop_low) / (stop_high - stop_low)
            };

            return interpolate_values(val_low, val_high, t);
        }
    }

    None
}

fn interpolate_values(a: &Value, b: &Value, t: f64) -> Option<Value> {
    match (a, b) {
        (Value::Number(na), Value::Number(nb)) => {
            let va = na.as_f64()?;
            let vb = nb.as_f64()?;
            Some(Value::Number(serde_json::Number::from_f64(
                va + (vb - va) * t,
            )?))
        }
        (Value::Array(aa), Value::Array(ab)) if aa.len() == ab.len() => {
            let result: Option<Vec<Value>> = crate::util::map_collect(
                aa.iter().zip(ab.iter()),
                |(ea, eb)| interpolate_values(ea, eb, t),
            );
            result.map(Value::Array)
        }
        (Value::String(sa), Value::String(sb)) => {
            if let (Some(ca), Some(cb)) = (
                strings::parse_color_to_array(sa),
                strings::parse_color_to_array(sb),
            ) {
                let result: Vec<Value> = ca
                    .iter()
                    .zip(cb.iter())
                    .map(|(a, b)| {
                        let v = a + (b - a) * t as f32;
                        Value::Number(serde_json::Number::from_f64(v as f64).unwrap())
                    })
                    .collect();
                Some(Value::Array(result))
            } else if t < 0.5 {
                Some(a.clone())
            } else {
                Some(b.clone())
            }
        }
        _ => {
            select_value!(t < 0.5 => Some(a.clone()); otherwise Some(b.clone()))
        }
    }
}

pub(super) fn eval_step(arr: &[Value], ctx: &EvalContext) -> Option<Value> {
    return_if!(arr.len() < 4 => None);

    let input = dispatch::evaluate_expression(arr.get(1)?, ctx)?.as_f64()?;
    let mut result = arr.get(2)?;
    for (stop, value) in numeric_stops(&arr[3..]) {
        if input >= stop {
            result = value;
        } else {
            break;
        }
    }

    Some(result.clone())
}

pub(super) fn eval_match(arr: &[Value], ctx: &EvalContext) -> Option<Value> {
    return_if!(arr.len() < 4 => None);

    let input = dispatch::evaluate_expression(arr.get(1)?, ctx)?;
    select_output(&arr[2..], ctx, |label| {
        let matches = if let Some(labels) = label.as_array() {
            labels
                .iter()
                .any(|label| comparison::values_equal(&input, label))
        } else {
            comparison::values_equal(&input, label)
        };
        Some(matches)
    })
}

pub(super) fn eval_case(arr: &[Value], ctx: &EvalContext) -> Option<Value> {
    return_if!(arr.len() < 3 => None);
    select_output(&arr[1..], ctx, |condition| {
        let value = dispatch::evaluate_expression(condition, ctx)?;
        Some(value.as_bool().unwrap_or(false))
    })
}

fn select_output(
    choices: &[Value],
    ctx: &EvalContext,
    matches: impl Fn(&Value) -> Option<bool>,
) -> Option<Value> {
    let (fallback, pairs) = choices.split_last()?;
    for pair in pairs.chunks_exact(2) {
        return_if!(matches(&pair[0])? => dispatch::evaluate_expression(&pair[1], ctx));
    }
    dispatch::evaluate_expression(fallback, ctx)
}

pub(super) fn eval_coalesce(arr: &[Value], ctx: &EvalContext) -> Option<Value> {
    for expr in &arr[1..] {
        if let Some(val) = dispatch::evaluate_expression(expr, ctx) {
            return_if!(!val.is_null() => Some(val));
        }
    }
    None
}
