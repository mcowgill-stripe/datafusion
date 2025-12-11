// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

use arrow::datatypes::{DataType, Field};
use datafusion_common::{internal_err, plan_err, Result};
use datafusion_expr::{
    binary::try_type_union_resolution, simplify::ExprSimplifyResult, when, ColumnarValue,
    Expr, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDFImpl, Signature, Volatility,
};
use std::sync::Arc;

#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkIf {
    signature: Signature,
}

impl Default for SparkIf {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkIf {
    pub fn new() -> Self {
        Self {
            signature: Signature::user_defined(Volatility::Immutable),
        }
    }
}

impl ScalarUDFImpl for SparkIf {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn name(&self) -> &str {
        "if"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        if arg_types.len() != 3 {
            return plan_err!(
                "Function 'if' expects 3 arguments but received {}",
                arg_types.len()
            );
        }

        if arg_types[0] != DataType::Boolean && arg_types[0] != DataType::Null {
            return plan_err!(
                "For function 'if' {} is not a boolean or null",
                arg_types[0]
            );
        }

        let target_types = try_type_union_resolution(&arg_types[1..])?;
        let mut result = vec![DataType::Boolean];
        result.extend(target_types);
        Ok(result)
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        internal_err!("return_field_from_args should be used instead")
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<Arc<Field>> {
        // IF returns the type of the then/else branches (arg_types[1])
        // The result is nullable if any of the branches is nullable
        let nullable = args.arg_fields.iter().skip(1).any(|f| f.is_nullable());
        let return_type = args.arg_fields[1].data_type().clone();
        Ok(Arc::new(Field::new("if", return_type, nullable)))
    }

    fn invoke_with_args(&self, _args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        internal_err!("if should have been simplified to case")
    }

    fn simplify(
        &self,
        args: Vec<Expr>,
        _info: &dyn datafusion_expr::simplify::SimplifyInfo,
    ) -> Result<ExprSimplifyResult> {
        let condition = args[0].clone();
        let then_expr = args[1].clone();
        let else_expr = args[2].clone();

        // Convert IF(condition, then_expr, else_expr) to
        // CASE WHEN condition THEN then_expr ELSE else_expr END
        let case_expr = when(condition, then_expr).otherwise(else_expr)?;

        Ok(ExprSimplifyResult::Simplified(case_expr))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::datatypes::DataType;
    use datafusion_expr::ReturnFieldArgs;

    #[test]
    fn test_if_nullability() {
        let if_func = SparkIf::new();

        // Test with non-nullable branches
        let condition_field = Arc::new(Field::new("cond", DataType::Boolean, false));
        let then_field = Arc::new(Field::new("then", DataType::Int32, false));
        let else_field = Arc::new(Field::new("else", DataType::Int32, false));

        let result = if_func
            .return_field_from_args(ReturnFieldArgs {
                arg_fields: &[
                    Arc::clone(&condition_field),
                    Arc::clone(&then_field),
                    Arc::clone(&else_field),
                ],
                scalar_arguments: &[None, None, None],
            })
            .unwrap();

        // Result should not be nullable when both branches are non-nullable
        assert!(!result.is_nullable());
        assert_eq!(result.data_type(), &DataType::Int32);

        // Test with nullable then branch
        let nullable_then = Arc::new(Field::new("then", DataType::Int32, true));

        let result = if_func
            .return_field_from_args(ReturnFieldArgs {
                arg_fields: &[
                    Arc::clone(&condition_field),
                    Arc::clone(&nullable_then),
                    Arc::clone(&else_field),
                ],
                scalar_arguments: &[None, None, None],
            })
            .unwrap();

        assert!(result.is_nullable());
        assert_eq!(result.data_type(), &DataType::Int32);

        // Test with nullable else branch
        let nullable_else = Arc::new(Field::new("else", DataType::Int32, true));

        let result = if_func
            .return_field_from_args(ReturnFieldArgs {
                arg_fields: &[
                    Arc::clone(&condition_field),
                    Arc::clone(&then_field),
                    Arc::clone(&nullable_else),
                ],
                scalar_arguments: &[None, None, None],
            })
            .unwrap();

        assert!(result.is_nullable());
        assert_eq!(result.data_type(), &DataType::Int32);
    }
}
