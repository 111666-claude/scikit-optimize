.. currentmodule:: skopt.optimizer

.. _optimizer:

Optimizer, an ask-and-tell interface
====================================

Use the ``Optimizer`` class directly when you want to control the optimization
loop. We refer to this as the ask-and-tell interface. This class is used
internally to implement the :ref:`minimize-functions`.

:class:`Candidate`
------------------
A candidate is a suggested point together with a stable id and one of the
lifecycle states ``pending``, ``completed`` or ``failed``.  Candidates are
returned by :meth:`Optimizer.ask_candidate` and resolved through
:meth:`Optimizer.tell_candidate` / :meth:`Optimizer.fail_candidate`.

:class:`Optimizer.ask_candidate`
--------------------------------
Like :meth:`Optimizer.ask`, but returns :class:`Candidate` objects.  Points
which are still pending from an earlier call -- possibly from an earlier
process -- are handed out again with their original identity before any new
point is drawn, so outstanding work is never dropped and never duplicated.

:class:`Optimizer.tell_candidate`
---------------------------------
Records the objective value for a candidate, matching by id rather than by
position, so results may arrive out of order.  A candidate can only be
completed once; attempting to report it again raises ``ValueError``.

:class:`Optimizer.fail_candidate`
---------------------------------
Marks a pending candidate as ``failed``/cancelled without an objective value.
The point never reaches the surrogate model and the best value is unchanged.

:class:`Optimizer.state_dict`, :class:`Optimizer.from_state_dict`, :class:`Optimizer.dump`, :class:`Optimizer.load`
---------------------------------------------------------------------------------------------------------------
Persist and restore a complete optimization session: configuration, search
space, fitted models, the candidate history including pending candidates, the
observation order and the exact random state.  ``dump`` writes atomically
through a temporary file, so a failed or interrupted write never replaces the
last valid checkpoint.  ``load`` does not consume random numbers, so restoring
the same checkpoint repeatedly yields the same trajectory.

.. code-block:: python

    >>> from skopt import Optimizer
    >>> opt = Optimizer([(-2.0, 2.0)], n_initial_points=2, random_state=1)
    >>> candidate = opt.ask_candidate()  # doctest: +SKIP
    >>> opt.tell_candidate(candidate, 0.42)  # doctest: +SKIP
    >>> opt.dump("session.pkl")  # doctest: +SKIP
    >>> resumed = Optimizer.load("session.pkl")  # doctest: +SKIP
    >>> resumed.ask_candidate()  # doctest: +SKIP

