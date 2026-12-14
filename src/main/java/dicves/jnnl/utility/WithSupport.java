package dicves.jnnl.utility;

import java.lang.annotation.ElementType;
import java.lang.annotation.Retention;
import java.lang.annotation.RetentionPolicy;
import java.lang.annotation.Target;

/**
 * Помечает код, написанный или изменённый AI-моделью.
 */
@WithSupport(model = "Claude Fable Latest", onlyEdited = false)
@Retention(RetentionPolicy.SOURCE)
@Target({ElementType.TYPE, ElementType.METHOD, ElementType.CONSTRUCTOR})
public @interface WithSupport {
  /** Название модели, которая писала или меняла код. */
  String model();

  /** {@code true} — модель только меняла существующий код человека, {@code false} — код написан моделью с нуля. */
  boolean onlyEdited();
}
