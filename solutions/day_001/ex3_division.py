def average_of_three(a, b, c):
    return (a + b + c) / 3   # without the brackets you'd get a + b + c/3


def minutes_to_hours(minutes):
    return minutes // 60, minutes % 60
    # Bonus: the built-in divmod(minutes, 60) does both at once.
