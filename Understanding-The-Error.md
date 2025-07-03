### i am getting this error: ValueError: Attempting to unscale FP16 gradients.
- if i apply half() of the model: self.norm1 = nn.LayerNorm(dim).half()
- if a change the code and apply convert dtype16 to dtype32 to dtype16
like this code: 
```
        norm1_x = self.norm1(x.float())
        norm1_x = norm1_x.half()
        x = self.attn1(norm1_x) + x

        norm2_x = self.norm2(x.float())
        norm2_x = norm2_x.half()
        x = self.attn2(norm2_x, context) + x 

        norm3_x = self.norm3(x.float())
        x = self.ff(norm3_x.half()) + x 
```
- if i am not covert to half then get this error: RuntimeError: expected scalar type Half but found Float